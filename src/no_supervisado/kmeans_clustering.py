import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

#Cargar dataset
df = pd.read_parquet("../../data/processed/customers_supervised.parquet")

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

# PCA a 4 componentes
pca = PCA(n_components=4)
X_pca = pca.fit_transform(X_scaled)

print("Varianza explicada acumulada (4 componentes):")
print(pca.explained_variance_ratio_.cumsum())

# Probar varios K
k_values = range(2, 9)

inertias = []
silhouette_scores = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)

    inertias.append(kmeans.inertia_)
    sil_score = silhouette_score(X_pca, labels)
    silhouette_scores.append(sil_score)

    print(f"K={k} | Inercia={kmeans.inertia_:.2f} | Silhouette={sil_score:.4f}")

# Graficas de evaluacion
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_values, inertias, marker='o')
plt.xlabel("Numero de clusters (K)")
plt.ylabel("Inercia")
plt.title("Elbow Method")

plt.subplot(1, 2, 2)
plt.plot(k_values, silhouette_scores, marker='o')
plt.xlabel("Numero de clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score por K")

plt.tight_layout()
plt.show()

# Elegir K (provisional)

BEST_K = 4

kmeans_final = KMeans(n_clusters=BEST_K, random_state=42, n_init=10)
df["cluster"] = kmeans_final.fit_predict(X_pca)

# Visualizacion en PCA 2D
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(
    X_pca_2d[:, 0],
    X_pca_2d[:, 1],
    c=df["cluster"],
    cmap="tab10",
    s=10,
    alpha=0.6
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Clusters de clientes (KMeans + PCA)")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

# Analisis rapido de clusters
cluster_summary = df.groupby("cluster")[behavior_features].mean()
print("\nResumen medio por cluster:")
print(cluster_summary)

df.to_parquet("../../data/processed/customers_supervised.parquet",index=False)
print("Parquet guardado.")
