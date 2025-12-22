import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

class CustomerDataset(Dataset):
    def __init__(self, dataframe, target_col):
        self.X = torch.tensor(
            dataframe.drop(columns=[target_col]).values,
            dtype=torch.float32
        )
        self.y = torch.tensor(
            dataframe[target_col].values,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(
    parquet_path: str,
    target_col: str,
    batch_size: int = 64,
    test_size: float = 0.25,
    random_state: int = 42
):

    # Cargar dataset
    df = pd.read_parquet(parquet_path)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Train / Validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    train_df = X_train.copy()
    train_df[target_col] = y_train.values

    val_df = X_val.copy()
    val_df[target_col] = y_val.values

    # Crear Datasets
    train_dataset = CustomerDataset(train_df, target_col)
    val_dataset = CustomerDataset(val_df, target_col)

    # Crear DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader
