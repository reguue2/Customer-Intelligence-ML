from dataset import create_dataloaders

train_loader, val_loader = create_dataloaders(
    parquet_path="../../data/processed/customers_classification_v2.parquet",
    target_col="will_purchase_next_period",
    batch_size=64
)

# Probar un batch
X_batch, y_batch = next(iter(train_loader))

print("Shape X batch:", X_batch.shape)
print("Shape y batch:", y_batch.shape)
print("Primeras etiquetas:", y_batch[:10])
