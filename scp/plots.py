import torch
import numpy as np
import matplotlib.pyplot as plt

from .model import LinearModel

def plot_decision_boundary(model, delta, test_dl):
    Xs, ys = [], []
    for x, y in test_dl:
        Xs.append(x)
        ys.append(y)
    X = torch.concatenate(Xs)
    y = torch.concatenate(ys)
    
    delta_X = delta.forward(X)
    w, b = model.get_weight_and_bias_ref()
    
    # Detach and convert to numpy
    # Ensure all data tensors are 2D (N, F) or 1D (N,) before using them
    delta_X_np = delta_X.detach().cpu().numpy().squeeze()
    w_np = w.detach().cpu().numpy().squeeze()
    b_np = b.detach().cpu().numpy().squeeze()
    X_np = X.detach().cpu().numpy().squeeze()
    y_np = y.detach().cpu().numpy().squeeze() 
    
    # If the number of features is 2, X_np and delta_X_np might become (N,) after squeeze if N=2.
    # Re-add the feature dimension if it was accidentally removed for 2 features.
    if X_np.ndim == 1:
        # Check if the length matches n_batch * n_features
        if len(X_np) == len(y_np) * 2: 
             X_np = X_np.reshape(-1, 2)
             delta_X_np = delta_X_np.reshape(-1, 2)
        else:
             # If it's a 1D array of features (N_samples=1, N_features=2), reshape to (1, 2)
             X_np = X_np.reshape(1, -1)
             delta_X_np = delta_X_np.reshape(1, -1)
    
    # Ensure y_np is 1D (N,) for boolean indexing
    if y_np.ndim > 1:
        y_np = y_np.flatten()
        
    # --- Calculate Movement Status ---
    # mask = True if any feature moved by more than 1e-6
    # Note: X_np and delta_X_np must have the same shape here (N, F)
    moved_mask = np.any((delta_X_np - X_np)**2 > 1e-12, axis=1)
    
    # Group the data based on movement status
    x_moved = delta_X_np[moved_mask]
    x_not_moved = X_np[~moved_mask]
    delta_x_moved = X_np[moved_mask]
    
    y_moved = y_np[moved_mask]
    y_not_moved = y_np[~moved_mask]
    
    # --- Plotting ---

    plt.figure(figsize=(10, 7))

    # 1. Plot 'not_moved' points (Marker: X)
    pos_nm = y_not_moved == 1
    neg_nm = y_not_moved == 0
    
    # Positive not_moved (X, Green)
    if np.any(pos_nm):
        # FIX: Apply mask first, then access columns
        plt.scatter(x_not_moved[pos_nm][:, 0], x_not_moved[pos_nm][:, 1], 
                    c='green', marker='x', s=100, linewidths=1.5,
                    label='Positive | not moved')
    # Negative not_moved (X, Red)
    if np.any(neg_nm):
        # FIX: Apply mask first, then access columns
        plt.scatter(x_not_moved[neg_nm][:, 0], x_not_moved[neg_nm][:, 1], 
                    c='red', marker='x', s=100, linewidths=1.5,
                    label='Negative | not moved')
        
    pos_m = y_moved == 1
    neg_m = y_moved == 0
    
    # Positive moved_from (Empty O, Green)
    if np.any(pos_m):
        # FIX: Apply mask first, then access columns
        plt.scatter(delta_x_moved[pos_m][:, 0], delta_x_moved[pos_m][:, 1], 
                    s=100, marker='o', 
                    facecolors='none', edgecolors='green', linewidths=1.5,
                    label='Positive | moved (from)')
        plt.scatter(x_moved[pos_m][:, 0], x_moved[pos_m][:, 1], 
                    c='green', marker='o', s=100,
                    label='Positive | moved (to)')

    # Negative moved_from (Empty O, Red)
    if np.any(neg_m):
        # FIX: Apply mask first, then access columns
        plt.scatter(delta_x_moved[neg_m][:, 0], delta_x_moved[neg_m][:, 1], 
                    s=100, marker='o', 
                    facecolors='none', edgecolors='red', linewidths=1.5,
                    label='Negative | moved (from)')
        plt.scatter(x_moved[neg_m][:, 0], x_moved[neg_m][:, 1], 
                    c='red', marker='o', s=100,
                    label='Negative | moved (to)')

    # 4. Plot Decision Boundary
    # Combine all X data to define line space
    all_x_data = np.concatenate((X_np[:, 0], delta_X_np[:, 0]))
    x1_min, x1_max = all_x_data.min(), all_x_data.max()
    x1 = np.linspace(x1_min - 0.5, x1_max + 0.5, 100)
    
    # Handle scalar or 1D array for w_np and b_np
    w0 = w_np[0] if w_np.ndim > 0 else w_np
    w1 = w_np[1] if w_np.ndim > 0 and w_np.size > 1 else 0
    b0 = b_np[0] if b_np.ndim > 0 else b_np
    
    if w1 != 0:
        x2 = -(w0 * x1 + b0) / w1
        plt.plot(x1, x2, color='black', linestyle='-', label='Decision Boundary')
    elif w0 != 0: # Vertical boundary case (w[1] is zero)
        plt.axvline(x=-b0 / w0, color='black', linestyle='-', label='Decision Boundary')
    # If both w0 and w1 are zero, there is no boundary to plot.

    # --- Final Plot Styling ---
    plt.xlabel('HIGH')
    plt.ylabel('SAT')
    plt.title('Decision Boundary after Strategic Training')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

def visualize_losses(model: LinearModel, loss_fn):
    # Setup Model
    w, b = model.get_weight_and_bias_ref()
    w_val = w.detach().numpy().tolist()
    b_val = b.item()

    # Setup Grid
    x_range = np.linspace(-3, 3, 100)
    y_range = np.linspace(-3, 3, 100)
    xx, yy = np.meshgrid(x_range, y_range)
    grid_tensor = torch.from_numpy(np.c_[xx.ravel(), yy.ravel()]).float()

    plot_labels = [-1, 1]

    # --- Pre-calculate all losses to fix the range ---
    results = {}

    for row, label_val in enumerate(plot_labels):
        tensor_val = 1.0 if label_val == 1 else 0.0
        targets = torch.full((grid_tensor.shape[0],), tensor_val)

        loss_output = loss_fn(grid_tensor, targets)
        loss_grid = loss_output.detach().view(xx.shape).numpy()

        # Store result
        results[(row, col)] = loss_grid

    # Define fixed levels for consistent color mapping
    global_min = np.min(results)
    global_max = np.max(results)
    levels = np.linspace(global_min, global_max, 30) # 30 discrete levels shared by all plots

    # Decision Boundary Line (x1 = -(w0*x0 + b) / w1)
    if w_val[1] != 0:
        decision_line = -(w_val[0] * x_range + b_val) / w_val[1]
    else:
        decision_line = None

    # --- Plotting ---
    fig, axes = plt.subplots(len(plot_labels), 1, figsize=(12, 10))

    for row, label_val in enumerate(plot_labels):
        ax = axes[row, 1]
        loss_grid = results[(row, 1)]

        # Use fixed 'levels' here
        c = ax.contourf(xx, yy, loss_grid, levels=levels, cmap='viridis', vmin=global_min, vmax=global_max)

        # Decision Boundary
        if decision_line is not None:
            ax.plot(x_range, decision_line, 'w--', linewidth=2, alpha=0.9)
            ax.set_ylim(y_range.min(), y_range.max())

        ax.set_title(f"S-Hinge\nLabel y={label_val}")
        ax.set_xlabel('$x_0$')
        ax.set_ylabel('$x_1$')

    # Add a single colorbar for the whole figure
    fig.subplots_adjust(right=0.85)
    cbar_ax = fig.add_axes([0.88, 0.15, 0.03, 0.7])
    fig.colorbar(c, cax=cbar_ax, label='Loss Value')

    plt.show()
