from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd

def create_dataloaders(X, y, test_size=0.2, val_size=0.1,
                       random_seed=None):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=random_seed
    )
    
    print(f"Train samples: {len(X_train)}, Validation samples: {len(X_val)}, Test samples: {len(X_test)}")

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)
    
    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    test_ds = TensorDataset(X_test, y_test)
    
    # Create DataLoader
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=len(val_ds))
    test_dl = DataLoader(test_ds, batch_size=len(test_ds))


    return train_dl, val_dl, test_dl


def generate_student_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic dataset of students with correlated features
    and a correlated outcome.

    Features:
    - HIGH: High School GPA (range 0-100)
    - SAT: SAT-style score (range 200-800)

    Outcome:
    - GPA: University GPA (range 0-100)
    """

    # Set a random seed for reproducibility
    rng = np.random.RandomState(seed)

    # --- 1. Define Feature Parameters ---

    # We center the normal distributions in the middle of their ranges
    # and set the std dev to (range / 6) so ~99.7% of data falls in range.

    # Feature 1: HIGH (High School GPA)
    mean_high = 50.0   # (100 + 0) / 2
    std_high = 16.67   # (100 - 0) / 6

    # Feature 2: SAT
    mean_sat = 500.0   # (800 + 200) / 2
    std_sat = 100.0    # (800 - 200) / 6

    # Define a moderate positive correlation (reasonable for GPA and SAT)
    correlation = 0.6

    # --- 2. Create Correlated Features ---

    # Create the mean vector
    mean_vector = [mean_high, mean_sat]

    # Create the covariance matrix
    covariance_val = correlation * std_high * std_sat
    cov_matrix = [
        [std_high**2, covariance_val],
        [covariance_val, std_sat**2]
    ]

    # Generate the 2D normally distributed features
    features = rng.multivariate_normal(mean_vector, cov_matrix, n_samples)

    # --- 3. Define Outcome Parameters ---

    # We'll create the outcome as:
    # GPA = intercept + (beta_1 * HIGH) + (beta_2 * SAT) + noise

    # These betas are chosen to balance the effects of the two features
    # and to keep the outcome centered around a reasonable mean (e.g., 70)
    intercept = 25.0
    beta_high = 0.4    # A 1-point increase in HIGH GPA adds 0.4 to GPA
    beta_sat = 0.05    # A 100-point increase in SAT adds 5 to GPA
    noise_std = 1.0    

    # --- 4. Generate Outcome and Final DataFrame ---

    # Calculate the outcome
    outcome = (
        intercept +
        beta_high * features[:, 0] +  # Component from HIGH
        beta_sat * features[:, 1] +   # Component from SAT
        rng.normal(0.0, noise_std, n_samples) # Add random noise
    )

    # --- 5. Clean and Package Data ---

    # Create the DataFrame
    df = pd.DataFrame(features, columns=['HIGH', 'SAT'])
    df['GPA'] = outcome
    df['pass'] = outcome > 70
    # df['pass'] = ((df['pass'] *2 ) - 1).astype(int)

    # This ensures no data point is "impossible" (e.g., GPA of 105 or SAT of 810)
    df['HIGH'] = df['HIGH'].clip(0, 100)
    df['SAT'] = df['SAT'].clip(200, 800)
    df['GPA'] = df['GPA'].clip(0, 100)

    df['SAT'] = (df['SAT'] - 200) / (600/2)
    df['HIGH'] = (df['HIGH'] - 0) / (100/2)

    return df
