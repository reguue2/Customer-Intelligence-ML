import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("../../data/processed/customers_supervised.parquet")

# Seleccionar solo features de comportamiento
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

# Convertir a DataFrame para inspeccion
X_scaled_df = pd.DataFrame(X_scaled, columns=behavior_features)

print("Datos escalados (head):")
print(X_scaled_df.head())

print("\nMedia por feature (debe =~ 0):")
print(X_scaled_df.mean())

print("\nDesviacion por feature (debe =~ 1):")
print(X_scaled_df.std())
