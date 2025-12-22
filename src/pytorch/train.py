import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from sklearn.metrics import roc_auc_score

from dataset import create_dataloaders
from model import CustomerMLP

# Configuracion
PARQUET_PATH = "../../data/processed/customers_classification_v2.parquet"
TARGET_COL = "will_purchase_next_period"

BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# DataLoaders
train_loader, val_loader = create_dataloaders(
    parquet_path=PARQUET_PATH,
    target_col=TARGET_COL,
    batch_size=BATCH_SIZE
)

# Modelo
input_dim = next(iter(train_loader))[0].shape[1]
model = CustomerMLP(input_dim=input_dim).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

print(f"Usando dispositivo: {DEVICE}")
print(f"Input dim: {input_dim}")

# Training loop
for epoch in range(1, EPOCHS + 1):
    # ---- TRAIN ----
    model.train()
    train_losses = []

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    train_loss = np.mean(train_losses)

    # Validacion
    model.eval()
    val_losses = []
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            val_losses.append(loss.item())

            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())

    val_loss = np.mean(val_losses)
    val_auc = roc_auc_score(all_targets, all_probs)

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val ROC-AUC: {val_auc:.4f}"
    )
