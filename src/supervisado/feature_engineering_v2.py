import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# Cargar dataset base
df = pd.read_parquet("../../data/processed/customers_supervised.parquet")

# Features base
behavior_features = [
    "total_spent",
    "num_transactions",
    "total_items",
    "avg_basket_value",
    "recency_days",
    "frequency_per_month",
    "lifetime_days"
]

target = "will_purchase_next_period"

# Transformaciones log
df["log_total_spent"] = np.log1p(df["total_spent"])
df["log_total_items"] = np.log1p(df["total_items"])
df["log_num_transactions"] = np.log1p(df["num_transactions"])


# Ratios de comportamiento
df["avg_spent_per_transaction"] = df["total_spent"] / (df["num_transactions"] + 1)
df["avg_items_per_transaction"] = df["total_items"] / (df["num_transactions"] + 1)
df["spent_per_lifetime_day"] = df["total_spent"] / (df["lifetime_days"] + 1)


# Cluster como feature
df["cluster"] = df["cluster"].astype("category")


# Seleccionar features finales
numerical_features = [
    "log_total_spent",
    "log_total_items",
    "log_num_transactions",
    "avg_spent_per_transaction",
    "avg_items_per_transaction",
    "spent_per_lifetime_day",
    "recency_days",
    "frequency_per_month",
    "lifetime_days"
]

categorical_features = ["country", "cluster"]

X_num = df[numerical_features]
X_cat = df[categorical_features]
y = df[target]


# One-Hot Encoding
X_cat_encoded = pd.get_dummies(X_cat, drop_first=True)


# Escalado numerico
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)

X_num_scaled_df = pd.DataFrame(
    X_num_scaled,
    columns=numerical_features,
    index=df.index
)


# Dataset final
X_final = pd.concat([X_num_scaled_df, X_cat_encoded], axis=1)

out_df = X_final.copy()
out_df[target] = y.values

# Convertir booleanos a 0/1
bool_cols = out_df.select_dtypes(include=["bool"]).columns
out_df[bool_cols] = out_df[bool_cols].astype(int)

out_df.to_parquet(
    "../../data/processed/customers_classification_v2.parquet",
    index=False
)

print("Dataset v2 guardado")
print("Shape final:", out_df.shape)
print("Distribucion target:")
print(out_df[target].value_counts(normalize=True))
