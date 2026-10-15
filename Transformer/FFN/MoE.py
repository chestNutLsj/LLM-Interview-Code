import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict, Any
from .FFN import FeedForwardNetwork as FFN


@dataclass
class MoERoutingOutput:
    router_logits: torch.Tensor  # (batch_size, seq_len, num_experts)
    router_probs: torch.Tensor  # (batch_size, seq_len, num_experts)
    topk_indices: torch.Tensor  # (batch_size, seq_len, top_k)
    topk_probs: torch.Tensor  # (batch_size, seq_len, top_k)
    aux_loss: Optional[torch.Tensor] = (
        None  # Scalar tensor for load balancing loss (if computed)
    )
    extra: Optional[Dict[str, Any]] = (
        None  # Any additional info (e.g., expert utilization stats)
    )


class MixtureOfExperts(nn.Module):
    """Base MoE FFN:
    - experts reuse the same FFN architecture but have separate parameters
    - subclasses can override routing() to add aux loss / bias routing / switch top-1
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
        activation: str = "gelu",
        bias: bool = True,
        dropout: float = 0.0,
        gate_bias: bool = True,
    ):
        super().__init__()
        assert (
            num_experts >= top_k >= 1
        ), "num_experts must be greater than or equal to top_k"

        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k

        # Router
        self.gate = nn.Linear(d_model, num_experts, bias=gate_bias)

        # Experts: reuse the FFN
        self.experts = nn.ModuleList(
            [
                FFN(
                    d_model=d_model,
                    d_ff=d_ff,
                    bias=bias,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(num_experts)
            ]
        )

    def routing(self, x: torch.Tensor) -> MoERoutingOutput:
        """
        Default routing implementation: plain top-k softmax routing, no aux loss
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        """
        # 1. Router logits and probabilities
        router_logits = self.gate(x)  # (batch_size, seq_len, num_experts)
        router_probs = F.softmax(
            router_logits, dim=-1
        )  # (batch_size, seq_len, num_experts)

        # 2. Top-k routing
        topk_probs, topk_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )  # (batch_size, seq_len, top_k)
        topk_probs = topk_probs / topk_probs.sum(
            dim=-1, keepdim=True
        )  # Re-normalize top-k probabilities

        return MoERoutingOutput(
            router_logits=router_logits,
            router_probs=router_probs,
            topk_indices=topk_indices,
            topk_probs=topk_probs,
            aux_loss=None,
            extra=None,
        )

    def _dispatch_and_combine(
        self, x: torch.Tensor, topk_indices: torch.Tensor, topk_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Dispatch tokens to experts based on top-k indices and probabilities, run expert FFNs, and combine outputs.
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            topk_indices: Tensor of shape (batch_size, seq_len, top_k) containing the indices of the selected experts
            topk_probs: Tensor of shape (batch_size, seq_len, top_k) containing the probabilities of the selected experts
        """
        batch_size, seq_len, _ = x.shape
        K = topk_indices.size(-1)

        # 1. Flatten batch and sequence dimensions for easier indexing
        x_flat = x.reshape(
            batch_size * seq_len, self.d_model
        )  # (batch_size * seq_len, d_model)
        topk_indices_flat = topk_indices.reshape(
            batch_size * seq_len, K
        )  # (batch_size * seq_len, top_k)
        topk_probs_flat = topk_probs.reshape(batch_size * seq_len, K)

        # 2. Output buffer
        out_flat = torch.zeros_like(x_flat)  # (batch_size * seq_len, d_model)

        # 3. For each expert, gather assigned tokens, run expert FFN, and scatter back results
        for expert_id, expert in enumerate(self.experts):
            # mask over: whether this token chooses this expoert in one of its top-k slots
            expert_mask = (
                topk_indices_flat == expert_id
            )  # (batch_size * seq_len, top_k)
            if not expert_mask.any():
                continue  # No tokens assigned to this expert, skip

            # Get all (token_idx, topk_slot) pairs routed to this expert
            token_indices, topk_indices = torch.where(expert_mask)
            # Gather inputs for this expert
            expert_inputs = x_flat[token_indices]  # (num_tokens_for_expert, d_model)
            # Run expert FFN
            expert_outputs = expert(expert_inputs)  # (num_tokens_for_expert, d_model)
            # Gather corresponding gate weights
            weights = topk_probs_flat[token_indices, topk_indices].unsqueeze(
                -1
            )  # (num_tokens_for_expert, 1)
            # Weighted accumulation back to token outputs
            out_flat[token_indices] += expert_outputs * weights
        out = out_flat.view(
            batch_size, seq_len, self.d_model
        )  # (batch_size, seq_len, d_model)
        return out

    def forward(self, x: torch.Tensor):
        """
        Forward pass for the Mixture of Experts.
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        Returns:
        """
        batch_size, seq_len, _ = x.shape
        assert _ == self.d_model, f"Input feature dimension must be {self.d_model}"

        # 1. Routing
        routing_out = self.routing(x)

        # 2. Dispatch tokens and combine expert outputs
        out = self._dispatch_and_combine(
            x, routing_out.topk_indices, routing_out.topk_probs
        )

        return out, routing_out


class MoEWithAuxLoss(MixtureOfExperts):
    """
    Traditional MoE with auxiliary load balancing loss computed from the router probabilities and top-1 expert assignments.
    """

    def __init__(self, *args, aux_loss_coef: float = 1e-2, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_loss_coef = aux_loss_coef

    def _compute_aux_loss(
        self, router_probs: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            router_probs: (batch_size, seq_len, num_experts)
            topk_indices: (batch_size, seq_len, top_k)

        We compute a simple Switch-style load balancing loss:
            L_aux = alpha * num_experts * sum_i (P_i * f_i)

        f_i: fraction of selected routes assigned to expert i (based on top-1 selection)
        P_i: average router probability mass on expert i
        """
        batch_size, seq_len, num_experts = router_probs.shape
        K = topk_indices.size(-1)

        # P_i: average router probability mass on expert i
        P = router_probs.mean(dim=[0, 1])  # (num_experts,)

        # f_i: actual selected fraction per expert
        one_hot = F.one_hot(
            topk_indices[:, :, 0], num_classes=num_experts
        ).float()  # (batch_size, seq_len, num_experts)
        f = one_hot.sum(dim=[0, 1, 2])  # (num_experts * seq_len * top_k)

        aux_loss = self.aux_loss_coef * num_experts * (P * f).sum()
        return aux_loss

    def routing(self, x: torch.Tensor) -> MoERoutingOutput:
        base = super().routing(x)
        aux_loss = self._compute_aux_loss(base.router_probs, base.topk_indices)
        return MoERoutingOutput(
            router_logits=base.router_logits,
            router_probs=base.router_probs,
            topk_indices=base.topk_indices,
            topk_probs=base.topk_probs,
            aux_loss=aux_loss,
            extra={
                "expert_fraction": F.one_hot(
                    base.topk_indices[:, :, 0], num_classes=self.num_experts
                )
                .float()
                .sum(dim=(0, 1, 2))
                / (x.size(0) * x.size(1) * self.top_k),
                "expert_prob_mean": base.router_probs.mean(dim=(0, 1)),
            },
        )


class MoELossFreeLB(MixtureOfExperts):
    """
    DeepSeek-style MoE with aux-loss-free load balancing via biased routing.
    - add expert-wise bias before top-k routing
    - update bias from observed expert load
    - no traditional aux loss in the main objective, but can still return routing stats in extra for monitoring
    """

    def __init__(
        self,
        *args,
        bias_update_speed: float = 1e-3,
        use_sigmoid_scores: bool = False,
        small_seq_aux_coef: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.bias_update_speed = bias_update_speed
        self.use_sigmoid_scores = use_sigmoid_scores
        self.small_seq_aux_coef = small_seq_aux_coef
        self.register_buffer(
            "expert_bias", torch.zeros(self.num_experts), persistent=True
        )

    def _score_fn(self, router_logits: torch.Tensor) -> torch.Tensor:
        if self.use_sigmoid_scores:
            return torch.sigmoid(router_logits)
        else:
            return F.softmax(router_logits, dim=-1)

    @torch.no_grad()
    def _update_expert_bias(self, topk_indices: torch.Tensor):
        """
        Update expert bias based on observed load.
        We compare actual routing fraction against the ideal 1 / num_experts and adjust bias to encourage under-utilized experts and discourage over-utilized ones.
        Args:
            router_logits: (batch_size, seq_len, num_experts)
            topk_indices: (batch_size, seq_len, top_k)
        """
        batch_size, seq_len, K = topk_indices.shape
        num_experts = self.num_experts

        one_hot = F.one_hot(
            topk_indices, num_classes=num_experts
        ).float()  # (batch_size, seq_len, top_k, num_experts)
        load = one_hot.sum(dim=(0, 1, 2)) / (batch_size * seq_len * K)  # (num_experts,)
        target = torch.full_like(load, 1.0 / num_experts)

        overload = load - target
        # overload expert => decrease bias
        # underload expert => increase bias
        self.expert_bias.sub_(self.bias_update_speed * torch.sign(overload))

    def _sequence_aux_loss(
        self, scores: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Optional sequence-wise auxiliary loss to encourage exploration in early training when biases are not yet well-tuned.
        Inspired by DeepSeek-V3's complmentary sequence-wise balance loss.
        """
        if self.small_seq_aux_coef <= 0.0:
            return torch.zeros((), device=scores.device, dtype=scores.dtype)

        batch_size, seq_len, num_experts = scores.shape
        K = topk_indices.size(-1)

        # Sequence-wise selected fraction f_i per batch sample
        one_hot = F.one_hot(
            topk_indices, num_classes=num_experts
        ).float()  # (batch_size, seq_len, top_k, num_experts)
        f = one_hot.sum(dim=(1, 2)) / (seq_len * K)  # (batch_size, num_experts)

        # Sequence-wise mean score P_i
        P = scores.mean(dim=1)  # (batch_size, num_experts)

        loss = self.small_seq_aux_coef * num_experts * (P * f).sum(dim=-1).mean()
        return loss

    def routing(self, x: torch.Tensor) -> MoERoutingOutput:
        router_logits = self.gate(x)  # (batch_size, seq_len, num_experts)

        # Original scores for weighting
        router_scores = self._score_fn(
            router_logits
        )  # (batch_size, seq_len, num_experts)

        # Biased logits/scores for selecting top-k experts
        biased_logits = router_logits + self.expert_bias.view(
            1, 1, -1
        )  # (batch_size, seq_len, num_experts)

        if self.use_sigmoid_scores:
            biased_scores = torch.sigmoid(biased_logits)
        else:
            biased_scores = F.softmax(biased_logits, dim=-1)

        # Routing decision uses biased scores
        topk_scores, topk_indices = torch.topk(
            biased_scores, self.top_k, dim=-1
        )  # (batch_size, seq_len, top_k)

        # combine weights usually renormalized over selected experts
        topk_probs = topk_scores / topk_scores.sum(dim=-1, keepdim=True)

        if self.training:
            self._update_expert_bias(topk_indices)

        seq_aux = self._sequence_aux_loss(router_scores, topk_indices)

        return MoERoutingOutput(
            router_logits=router_logits,
            router_probs=router_scores,
            topk_indices=topk_indices,
            topk_probs=topk_probs,
            aux_loss=seq_aux if self.small_seq_aux_coef > 0.0 else None,
            extra={
                "biased_scores": biased_scores,
                "expert_bias": self.expert_bias.detach().clone(),
            },
        )


# ---------------------------------------------------------------------------
# 模块级工具函数: 不依赖 MoE 实例, 单独演示 top-k 路由逻辑
# ---------------------------------------------------------------------------

def moe_router(x, gate, top_k=2):
    """
    独立 Router: 给定输入和 gate 权重, 返回每个 token 选中的 expert 及权重。

    等价于 MixtureOfExperts.routing() 的核心逻辑, 但不依赖类实例,
    适合面试手撕和单元测试。

    Args:
        x:      (B, T, d_model)
        gate:   nn.Linear(d_model, num_experts)
        top_k:  每个 token 激活几个 expert

    Returns:
        topk_probs: (B, T, top_k) — 归一化后的 expert 权重
        topk_idx:   (B, T, top_k) — 选中的 expert 编号

    注意: top-k 选出后需要重新归一化 —— 选出的 k 个 softmax 权重和 < 1。
    """
    logits = gate(x)
    probs = F.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, top_k, dim=-1)
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
    return topk_probs, topk_idx
