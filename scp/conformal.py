import torch
import numpy as np
from torch.utils.data import DataLoader
from .delta import BaseDelta
from .model import LinearModel

class SplitConformalPrediction:
    """
    Split Conformal Prediction for Binary Classification.
    Adapted for Strategic Classification to handle strategic data shifts via Delta.
    """
    def __init__(self, model: LinearModel, device: torch.device = torch.device('cpu')):
        self.model = model
        self.device = device
        self.q = None
        self.alpha = None

    def score_function(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Calculates non-conformity scores.
        Score = 1 - predicted_probability_of_true_class
        """
        # Get probabilities for class 1
        probs = self.model.predict_proba(x).squeeze()
        
        # Handle scalar case if batch size is 1
        if probs.ndim == 0:
            probs = probs.unsqueeze(0)
            
        # If y=1, we want 1 - P(Y=1|X)
        # If y=0, we want 1 - P(Y=0|X) = P(Y=1|X)
        # Assuming y is binary 0/1
        scores = torch.where(y == 1, 1 - probs, probs)
        return scores

    def calibrate(self, calibration_loader: DataLoader, alpha: float = 0.1, delta: BaseDelta = None):
        """
        Calibrates the conformal predictor on the calibration set.
        
        Args:
            calibration_loader: DataLoader for calibration data
            alpha: Error rate (e.g., 0.1 for 90% coverage)
            delta: Optional strategic delta to apply to inputs before scoring
        """
        self.model.eval()
        self.alpha = alpha
        scores_list = []
        
        with torch.no_grad():
            for x, y in calibration_loader:
                x, y = x.to(self.device), y.to(self.device)
                
                if delta:
                    x = delta(x)
                    
                scores = self.score_function(x, y)
                scores_list.append(scores)
        
        all_scores = torch.cat(scores_list).cpu().numpy()
        n = len(all_scores)
        
        # Calculate q_hat using finite sample correction
        # We want the (1-alpha) quantile, corrected to ceil((n+1)(1-alpha))/n
        level = np.ceil((n + 1) * (1 - alpha)) / n
        level = min(1.0, max(0.0, level))
        
        self.q = np.quantile(all_scores, level, method='higher')
        
        return self.q

    def predict(self, test_loader: DataLoader, delta: BaseDelta = None):
        """
        Produces prediction sets for the test set.
        
        Returns:
            List of lists, where each inner list contains the predicted classes (0, 1, or both/neither)
        """
        if self.q is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")
            
        self.model.eval()
        prediction_sets = []
        
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(self.device)
                
                if delta:
                    x = delta(x)
                    
                probs = self.model.predict_proba(x).squeeze()
                
                if probs.ndim == 0:
                    probs = probs.unsqueeze(0)
                
                # Construct sets
                # Include 0 if score(x, 0) <= q => probs <= q
                # Include 1 if score(x, 1) <= q => 1 - probs <= q => probs >= 1 - q
                
                batch_sets = []
                for p in probs:
                    s = []
                    if p <= self.q:
                        s.append(0)
                    if p >= 1 - self.q:
                        s.append(1)
                    batch_sets.append(s)
                prediction_sets.extend(batch_sets)
                
        return prediction_sets

    def evaluate(self, test_loader: DataLoader, delta: BaseDelta = None):
        """
        Evaluates coverage and average set size on a test set.
        """
        sets = self.predict(test_loader, delta)
        
        covered = 0
        total = 0
        set_sizes = []
        
        set_idx = 0
        # Iterate loader again to get labels
        with torch.no_grad():
             for _, y in test_loader:
                 y = y.to(self.device)
                 
                 batch_size = y.shape[0]
                 batch_sets = sets[set_idx : set_idx + batch_size]
                 set_idx += batch_size
                 
                 for i in range(batch_size):
                     if y[i].item() in batch_sets[i]:
                         covered += 1
                     set_sizes.append(len(batch_sets[i]))
                 total += batch_size
                 
        return {
            'coverage': covered / total if total > 0 else 0,
            'avg_set_size': np.mean(set_sizes) if set_sizes else 0,
            'q': self.q
        }
