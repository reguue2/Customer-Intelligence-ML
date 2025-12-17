import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_parquet("../../data/processed/customers_supervised.parquet")

# Features de comportamiento
behavior_features = [
    "total_spent",
    "num_transactions",
    "total_items",
    "avg_basket_value",
    "recency_days",
    "frequency_per_month",
    "lifetime_days"
]

X = df[behavior_features].copy()

# Escalar
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA sin limitar componentes (para ver varianza)
pca_full = PCA()
pca_full.fit(X_scaled)

explained_variance = pca_full.explained_variance_ratio_

print("Varianza explicada por componente:")
for i, var in enumerate(explained_variance, start=1):
    print(f"PC{i}: {var:.4f}")

print("\nVarianza acumulada:")
cumulative_variance = explained_variance.cumsum()
for i, var in enumerate(cumulative_variance, start=1):
    print(f"PC1..PC{i}: {var:.4f}")

# PCA a 2 componentes (para visualizacion)
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

# Convertir a DataFrame
pca_df = pd.DataFrame(
    X_pca_2d,
    columns=["PC1", "PC2"]
)

# Grafica PCA
plt.figure(figsize=(8, 6))
plt.scatter(pca_df["PC1"], pca_df["PC2"], s=10, alpha=0.5)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA – Proyeccion de clientes (2D)")
plt.grid(True)
plt.show()
