import torch
import torch.nn
import torch.nn.functional as F


class ColumnParallelLinear:
    """
        沿输出列切分 Linear 层。

        MHA 中 W_q/k/v 的完整 shape = (d_model, d_model)，切到 world_size 台
    GPU:
        每 rank 持有 (d_model, d_model // world_size)

        参数命名对齐 LLM 习惯:
        d_model:   完整输出维度（切分前）
        rank:      当前 GPU 编号
        world_size: 总 GPU 数
    """

    def __init__(self, d_model, world_size, rank) -> None:
        assert d_model % world_size == 0, "d_model must be divisible by world_size"
        self.d_per_rank = d_model // world_size  # 每个 rank 持有的输出维度

        torch.manual_seed(
            rank
        )  # 设置随机种子以确保每个 rank 分到的权重不同（模拟多GPU各自host独立的参数）
        self.weight = torch.randn(d_model, self.d_per_rank) * 0.02

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, d_model)
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, d_per_rank)
        """
        return F.linear(x, self.weight)


class RowParallelLinear:
    """
    沿输入行切分 Linear 层，forward后需要allreduce。

    MHA 中 W_o 的完整 shape = (d_model, d_model)，切到 world_size 台 GPU：
        每 rank 持有 (d_model // world_size, d_model)
    """

    def __init__(self, d_model, world_size, rank) -> None:
        assert d_model % world_size == 0, "d_model must be divisible by world_size"
        self.d_per_rank = d_model // world_size  # 每个 rank 持有的输入维度

        torch.manual_seed(
            rank + world_size
        )  # +world size是避免和ColumnParallelLinear的随机种子冲突
        self.weight = torch.randn(self.d_per_rank, d_model) * 0.02

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, d_per_rank)
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, d_model)
        """
        return F.linear(x, self.weight)


class TensorParallelMHA:
    def __init__(self, d_model, num_heads, world_size, rank) -> None:
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % world_size == 0, "num_heads must be divisible by world_size"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_per_rank = num_heads // world_size  # 每个 rank 持有的 head 数量
        self.d_k = d_model // num_heads  # 每个 head 的维度
        self.dim_per_rank = (
            d_model // world_size
        )  # 每个 rank 持有的维度，等价于 d_k * head_per_rank
        self.rank = rank
        self.world_size = world_size

        self.W_q = ColumnParallelLinear(d_model, world_size, rank)
        self.W_k = ColumnParallelLinear(d_model, world_size, rank)
        self.W_v = ColumnParallelLinear(d_model, world_size, rank)
        self.W_o = RowParallelLinear(d_model, world_size, rank)

    def forward(self, x, mask=None):
        # x: (batch_size, seq_len, d_model)，各rank持有相同的副本
        batch_size, seq_len, _ = x.shape

        # 1. 投影、拆头
        Q = self.W_q.forward(x)  # Q: (batch_size, seq_len, d_k * head_per_rank)
        K = self.W_k.forward(x)
        V = self.W_v.forward(x)

        Q = Q.view(batch_size, seq_len, self.head_per_rank, self.d_k).transpose(
            1, 2
        )  # (batch_size, head_per_rank, seq_len, d_k)
        K = K.view(batch_size, seq_len, self.head_per_rank, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.head_per_rank, self.d_k).transpose(1, 2)

        # 2. 各自计算注意力分数
        d_k = self.d_k
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(d_k, dtype=torch.float32)
        )
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attention = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(
            attention, V
        )  # (batch_size, head_per_rank, seq_len, d_k)

        # 3. 合并头
        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.dim_per_rank)
        )

        # 4. 输出投影
        out_partial = self.W_o.forward(attn_out)  # (batch_size, seq_len, d_model)

        # 5. allreduce: 对结果进行聚合
        return out_partial


def all_reduce(tensors: torch.Tensor):
    """
    模拟 allreduce-sum：N个rank的tensor逐元素求和。
    带宽：O(2(N-1)/N x data_size)，接近常量

    Args:
        tensors (list of torch.Tensor): N个rank的tensor列表，shape为(batch_size, seq_len, d_model)
    Returns:
        torch.Tensor: 聚合后的tensor，shape为(batch_size, seq_len, d_model)，每个rank得到相同的结果
    """
    result = torch.zeros_like(
        tensors[0]
    )  # 开辟一个shape为(batch_size, seq_len, d_model)的零张量
    for tensor in tensors:
        result += tensor
    return result
