import os
import torch
import shutil
import tempfile

from collections import defaultdict
from torch.utils.data import DataLoader

from .delta import BaseDelta
from .model import LinearModel

class StrategicTrainer:
    def __init__(self,
                 model: LinearModel,
                 loss_fn: callable,
                 optimizer: torch.optim.Optimizer,
                 eval_delta: BaseDelta,
                 device: torch.device = torch.device('cpu'),
                ):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.delta = eval_delta
        self.device = device
        
    def fit(self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            test_loader: DataLoader,
            num_epochs: int,
            early_stopping=100):
        metrics = defaultdict(list)
        self.model.to(self.device)
        best_acc = 0.0
        best_epoch = 0
        epochs_no_improve = 0
        
        # Create temp directory
        temp_dir = tempfile.mkdtemp()
        best_model_path = os.path.join(temp_dir, 'best_model.pt')

        try:
            for epoch in range(num_epochs):
                self.model.train()
                for i, (x, y) in enumerate(train_loader):
                    x, y = x.to(self.device), y.to(self.device)
                    
                    with torch.no_grad(): # calculate accuracy
                        delta_x = self.delta(x)
                        y_pred = self.model.predict(delta_x)
                        acc = (y == y_pred).float().mean()
                    
                    self.optimizer.zero_grad()
                    loss = self.loss_fn(x, y)
                    loss.backward()
                    self.optimizer.step()
                    
                    metrics['train'].append({
                        'epoch': epoch,
                        'iteration': i,
                        'loss': loss.item(),
                        'acc': acc.item()
                    })
                    
                    # Record Weights
                    w, b = self.model.get_weight_and_bias_ref()
                    metrics['weights'].append({
                        'epoch': epoch,
                        'iteration': i,
                        'w0': w[0][0].item(),
                        'w1': w[0][1].item(),
                        'b': b
                    })

                # Validation
                self.model.eval()
                val_metrics = self.evaluate(val_loader)
                metrics['eval'].append({
                    'epoch': epoch,
                    'loss': val_metrics['loss'],
                    'acc': val_metrics['acc']
                })
                
                # Test
                self.model.eval()
                test_metrics = self.evaluate(test_loader)
                metrics['test'].append({
                    'epoch': epoch,
                    'loss': test_metrics['loss'],
                    'acc': test_metrics['acc']
                })
                            
                # Early Stopping
                val_acc = val_metrics['acc']
                if val_acc > best_acc:
                    best_acc = val_acc
                    torch.save(self.model.state_dict(), best_model_path)
                    epochs_no_improve = 0
                    best_epoch = epoch
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= early_stopping:
                        print(f"Early stopping at epoch {epoch}")
                        self.model.load_state_dict(torch.load(best_model_path))
                        print(f"Loading best model from epoch {best_epoch} with val acc {best_acc:.4f}")
                        break
            
            if epochs_no_improve < early_stopping and os.path.exists(best_model_path):
                print(f"Training finished. Loading best model from epoch {best_epoch} with val acc {best_acc:.4f}")
                self.model.load_state_dict(torch.load(best_model_path))
        
        finally:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

        return metrics
            

    def evaluate(self, data_loader: DataLoader):
        self.model.eval()
        metrics = []
        with torch.no_grad():
            for i, (x, y) in enumerate(data_loader):
                x, y = x.to(self.device), y.to(self.device)
                delta_x = self.delta(x) # Apply strategic manipulation
                loss = self.loss_fn(x, y)
                y_pred = self.model.predict(delta_x)
                accuracy = (y_pred == y).float().mean()
                metrics.append({
                    # 'iteration': i,
                    'loss': loss.item(),
                    'acc': accuracy.item()
                })
        avg_loss = sum(m['loss'] for m in metrics) / len(metrics)
        avg_acc = sum(m['acc'] for m in metrics) / len(metrics)
        return {'loss': avg_loss, 'acc': avg_acc}