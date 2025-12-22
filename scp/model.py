import torch
import torch.nn as nn

class LinearModel(nn.Module):
    def __init__(self,
                 input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.linear(X)

    def predict_proba(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def predict(self, x, threshold=0.5):
        probs = self.predict_proba(x)
        return (probs >= threshold).float()

    def w_norm(self):
        return torch.linalg.vector_norm(self.linear.weight)
    
    def get_weight_and_bias_ref(self):
        return self.linear.weight, self.linear.bias


class HingeLoss(torch.nn.Module):
    def __init__(self, model: LinearModel):
        super().__init__()
        self.model = model

    def forward(self, x, y):
        y_hinge = 2 * y - 1
        hinge = 1 - y_hinge * self.model.forward(x)
        return torch.clamp_min(hinge, 0).mean()


class StrategicHingeLoss(torch.nn.Module):
    def __init__(self, model: LinearModel, cost: float = 1.0):
        super().__init__()
        self.model = model
        self.cost = cost

    def forward(self, x, y):
        y_hinge = 2 * y - 1
        hinge = 1 - y_hinge * (self.model.forward(x) + ((2 / self.cost) * self.model.w_norm()))
        return torch.clamp_min(hinge, 0).mean()

class L2Regularization(torch.nn.Module):
    def __init__(self, reg_lambda: float):
        super().__init__()
        self.reg_lambda = reg_lambda

    def forward(self, model):
        return self.reg_lambda * (model.w_norm() ** 2)