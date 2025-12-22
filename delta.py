import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseDelta(nn.Module, ABC):
    """
    Interface for the strategic response function (Delta).
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calculates the strategic response x_strat given the original input x.
        """
        pass

class IdentityDelta(BaseDelta):
    """
    The Identity Delta returns the input x unchanged (no strategic behavior).
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

class LinearDelta(BaseDelta):
    """
    The Linear Delta.
    Moves points that are currently negative (f(x) < 0) but close enough 
    to the boundary (within cost_weight) onto the decision boundary.
    """
    def __init__(self, model, cost_weight: float = 1.0):
        super().__init__(model)
        self.cost_weight = cost_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get weight (1, n_features) and scalar norm
        w, _ = self.model.get_weight_and_bias_ref()
        w_norm = self.model.w_norm()

        # 1. Calculate distance to decision boundary
        # If f(x) < 0, distance to boundary is positive (-f(x)/||w||)
        d = - (self.model(x) / w_norm)  # Shape: (n_batch, 1)

        # 2. Identify points to move
        # Condition: Currently negative (d > 0) AND within budget (d <= cost)
        mask = (d >= 0) & (d <= 1 / self.cost_weight) # Shape: (n_batch, 1)
        mask_idx = mask.view(-1)                 # Shape: (n_batch,) for indexing

        # 3. Initialize output as copy of input
        x_prime = x.clone()

        # 4. Project only the masked points onto the boundary
        # Logic: New_Point = Old_Point + Distance * Unit_Normal_Vector
        # Dimensions: (N_subset, 1) * (1, F) = (N_subset, F)
        if mask_idx.any():
            update = (d[mask_idx] / w_norm) * w
            x_prime[mask_idx] = x[mask_idx] + update

        return x_prime
