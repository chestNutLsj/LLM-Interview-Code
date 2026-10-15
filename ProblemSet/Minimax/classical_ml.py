import torch


class LinearRegression:
    def __init__(self, n_features):
        self.w = torch.randn(n_features, 1) * 0.01  # (d,1)
        self.b = torch.tensor(0.0)  # scalar

    def forward(self, X):
        """
        X: (n, d)
        """
        return X @ self.w + self.b  # (n,1)

    def compute_loss(self, X, y):
        y_pred = self.forward(X)
        return torch.mean((y_pred - y) ** 2)

    def backward(self, X, y, lr=0.01):
        n = X.shape[0]
        y_pred = self.forward(X)
        error = y_pred - y  # (n,1)

        grad_loss_y_pred = (2 / n) * error  # (n,1)
        grad_y_pred_weight = X  # (n,d)
        grad_y_pred_bias = 1

        grad_loss_weight = torch.matmul(
            grad_y_pred_weight.transpose(-1, -2), grad_loss_y_pred
        )  # (d,1)
        grad_loss_bias = torch.sum(grad_loss_y_pred)

        self.w -= lr * grad_loss_weight
        self.b -= lr * grad_loss_bias

    def train(self, X, y, lr=0.01, n_epochs=100):
        for epoch in range(n_epochs):
            loss = self.compute_loss(X, y)
            self.backward(X, y, lr)
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: loss = {loss:.6f}")


class LogisticRegression:
    def __init__(self, n_feat):
        self.weight = torch.randn(n_feat, 1) * 0.1
        self.bias = torch.tensor(0.0)

    def sigmoid(self, x):
        return 1 / (1 + torch.exp(-x))

    def forward(self, X):
        return self.sigmoid(X @ self.weight + self.bias)

    def compute_loss(self, X, y, eps=1e-8):
        y_pred = self.forward(X)
        cross_entropy_loss = -torch.mean(
            y * torch.log(y_pred + eps) + (1 - y) * torch.log(1 - y_pred + eps)
        )
        return cross_entropy_loss

    def backward(self, X, y, lr=0.01):
        n = X.shape[0]
        y_pred = self.forward(X)

        grad_loss_y_pred = (y_pred - y) / (y_pred * (1 - y_pred) * n)
        grad_y_pred_sigmoid = y_pred * (1 - y_pred)
        grad_sigmoid_weight = X
        grad_sigmoid_bias = 1

        grad_loss_sigmoid = (y_pred - y) / n
        grad_loss_weight = grad_sigmoid_weight.T @ grad_loss_sigmoid
        grad_loss_bias = torch.sum(y_pred - y) / n

        self.weight -= lr * grad_loss_weight
        self.bias -= lr * grad_loss_bias

    def train(self, X, y, lr=0.01, n_epochs=100, eps=1e-8):
        for epoch in range(n_epochs):
            loss = self.compute_loss(X, y, eps)
            self.backward(X, y, lr)
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: loss = {loss:.6f}")


class Linear:
    def __init__(self, in_features, out_features):
        self.Weight = torch.randn(in_features, out_features) * torch.sqrt(
            torch.tensor(2.0 / in_features)
        )  # (d_in, d_out)
        self.bias = torch.zeros(out_features)  # (d_out,)

        self.X = None  # activations

    def forward(self, X):
        self.X = X
        return X @ self.Weight + self.bias

    def backward(self, grad_out):
        self.dWeight = self.X.T @ grad_out
        self.dbias = grad_out.sum(dim=0)
        dX = grad_out @ self.Weight.T

        return dX

    def zero_grad(self):
        self.dWeight = None
        self.dbias = None


class ReLU:
    def __init__(self) -> None:
        self.X = None

    def forward(self, X):
        self.X = X
        return torch.maximum(X, torch.tensor(0.0))

    def backward(self, grad_out):
        grad_in = grad_out.clone()
        grad_in[self.X <= 0] = 0
        return grad_in


class ResidualBlock:
    def __init__(self, layers):
        # layers: [Linear(d,d), ReLU(), Linear(d,d)]  ← 内部 d_in == d_out
        self.layers = layers

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out + X

    def backward(self, grad_out):
        grad_skip = grad_out
        grad_block = grad_out.clone()
        for layer in reversed(self.layers):
            grad_block = layer.backward(grad_block)
        return grad_block + grad_skip


class MSELoss:
    def __init__(self):
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred, y_true):
        self.y_pred = y_pred
        self.y_true = y_true
        return torch.mean((y_pred - y_true) ** 2)

    def backward(self):
        n = self.y_pred.size(0)
        return (2 / n) * (self.y_pred - self.y_true)


class StochasticGradientDescent:
    def __init__(self, linear_layers, lr=0.01, momentum=0.0):
        self.layers = linear_layers
        self.lr = lr
        self.momentum = momentum
        self.v = {}

    def step(self):
        for i, layer in enumerate(self.layers):
            dW, db = layer.dWeight, layer.dbias
            if dW is None or db is None:
                continue

            if self.momentum > 0:
                if i not in self.v:
                    self.v[i] = (torch.zeros_like(dW), torch.zeros_like(db))
                v_W, v_b = self.v[i]
                v_W = self.momentum * v_W + dW
                v_b = self.momentum * v_b + db
                self.v[i] = (v_W, v_b)
                layer.Weight -= self.lr * v_W
                layer.bias -= self.lr * v_b
            else:
                layer.Weight -= self.lr * dW
                layer.bias -= self.lr * db

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()


class AdamW:
    def __init__(
        self,
        linear_layers,
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
    ):
        self.layers = linear_layers
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self):
        self.t += 1
        for i, layer in enumerate(self.layers):
            dW = layer.dWeight
            db = layer.dbias
            if dW is None or db is None:
                continue

            if i not in self.m:
                self.m[i] = (torch.zeros_like(dW), torch.zeros_like(db))
                self.v[i] = (torch.zeros_like(dW), torch.zeros_like(db))

            m_W, m_b = self.m[i]
            v_W, v_b = self.v[i]

            m_W = self.beta1 * m_W + (1 - self.beta1) * dW
            m_b = self.beta1 * m_b + (1 - self.beta1) * db

            v_W = self.beta2 * v_W + (1 - self.beta2) * dW**2
            v_b = self.beta2 * v_b + (1 - self.beta2) * db**2

            m_W_hat = m_W / (1 - self.beta1**self.t)
            m_b_hat = m_b / (1 - self.beta1**self.t)
            v_W_hat = v_W / (1 - self.beta2**self.t)
            v_b_hat = v_b / (1 - self.beta2**self.t)

            layer.Weight -= self.lr * (
                m_W_hat / (torch.sqrt(v_W_hat) + self.eps)
                + self.weight_decay * layer.Weight
            )
            layer.bias -= self.lr * (
                m_b_hat / (torch.sqrt(v_b_hat) + self.eps)
                + self.weight_decay * layer.bias
            )

            self.m[i] = (m_W, m_b)
            self.v[i] = (v_W, v_b)

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()


class LayerNorm:
    def __init__(self, d, eps=1e-5, lr=0.01):
        self.gamma = torch.ones(d)
        self.beta = torch.zeros(d)
        self.eps = eps
        self.lr = lr
        self.x = None
        self.mean = None
        self.var = None
        self.x_norm = None

    def forward(self, x):
        # x:(n, d)
        self.x = x
        self.mean = x.mean(dim=-1, keepdim=True)
        self.var = ((x - self.mean) ** 2).mean(dim=-1, keepdim=True)
        self.x_norm = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return self.x_norm * self.gamma + self.beta

    def backward(self, grad_y):
        # grad_y: (n, d)
        n = grad_y.size(0)
        grad_beta = grad_y.sum(dim=0)  # (d,)
        grad_gamma = (grad_y * self.x_norm).sum(dim=0)  # (d,)

        grad_x_norm = grad_y * self.gamma  # (n, d)
        sigma = torch.sqrt(self.var + self.eps)  # (n, 1)

        grad_x = (1 / (n * sigma)) * (
            n * grad_x_norm
            - grad_x_norm.sum(dim=-1, keepdim=True)
            - self.x_norm * (grad_x_norm * self.x_norm).sum(dim=-1, keepdim=True)
        )

        self.gamma -= self.lr * grad_gamma
        self.beta -= self.lr * grad_beta

        return grad_x


class RMSNorm:
    def __init__(self, d, eps=1e-5, lr=0.01):
        self.gamma = torch.ones(d)
        self.eps = eps
        self.lr = lr

        self.x = None
        self.rms = None
        self.x_norm = None

    def forward(self, x):
        # x:(n,d)
        self.x = x
        self.rms = torch.sqrt((x**2).mean(dim=-1, keepdim=True))
        self.x_norm = x / (self.rms + self.eps)

        return self.x_norm * self.gamma

    def backward(self, grad_y):
        grad_gamma = (grad_y * self.x_norm).sum(dim=0)
        grad_x_norm = grad_y * self.gamma

        rms = self.rms + self.eps
        correction = (grad_x_norm * self.x_norm).mean(dim=-1, keepdim=True)
        grad_x = (grad_x_norm - self.x_norm * correction) / rms

        self.gamma -= self.lr * grad_gamma
        return grad_x


class MultiLayerPerceptron:
    def __init__(self, layers, loss_fn):
        # Layers: [Linear(2,16), ReLU, Linear(16,8), ReLU, Linear(8,1)]
        self.layers = layers
        self.loss_fn = loss_fn
        self.linear_layers = self._collect_linear()

    def _collect_linear(self):
        result = []
        for layer in self.layers:
            if isinstance(layer, Linear):
                result.append(layer)
            elif isinstance(layer, ResidualBlock):
                for sub in layer.layers:
                    if isinstance(sub, Linear):
                        result.append(sub)

        return result

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)

        return out

    def backward(self):
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def train(self, X, y, optimizer, n_epochs=100):
        for epoch in range(n_epochs):
            y_pred = self.forward(X)
            loss = self.loss_fn.forward(y_pred, y)
            optimizer.zero_grad()
            self.backward()
            optimizer.step()
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: loss = {loss:.6f}")


if __name__ == "__main__":

    model = MultiLayerPerceptron(
        layers=[
            RMSNorm(2),
            Linear(2, 16),
            ReLU(),
            RMSNorm(16),
            ResidualBlock(
                [
                    Linear(16, 16),
                    ReLU(),
                    Linear(16, 16),
                ]
            ),
            RMSNorm(16),
            ReLU(),
            Linear(16, 1),
        ],
        loss_fn=MSELoss(),
    )
    opti = StochasticGradientDescent(model.linear_layers, lr=0.1, momentum=0.9)
    X = torch.randn(500, 2)
    y = torch.sin(X[:, 0:1]) + torch.cos(X[:, 1:2]) + torch.randn(500, 1) * 0.1

    model.train(X, y, opti, n_epochs=200)
