from dataset import create_dataloaders
from model import CustomerMLP

# Crear loaders
train_loader, _ = create_dataloaders(
    parquet_path="../../data/processed/customers_classification_v2.parquet",
    target_col="will_purchase_next_period",
    batch_size=64
)

# Obtener un batch
X_batch, y_batch = next(iter(train_loader))

# Crear modelo
model = CustomerMLP(input_dim=X_batch.shape[1])

# Forward pass
outputs = model(X_batch)

print("Shape input:", X_batch.shape)
print("Shape output:", outputs.shape)
print("Primeros outputs:", outputs[:10])
