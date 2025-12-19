import pandas as pd
from sklearn.preprocessing import StandardScaler

#Cargar dataset
df = pd.read_parquet("../../data/processed/customers_supervised.parquet")

print("Shape original:", df.shape)

# Definir features y target
behavior_features = [
    "total_spent",
    "num_transactions",
    "total_items",
    "avg_basket_value",
    "recency_days",
    "frequency_per_month",
    "lifetime_days"
]

categorical_features = ["country"]

target = "will_purchase_next_period"

X_num = df[behavior_features]
X_cat = df[categorical_features]
y = df[target]

# One-Hot Encoding de country

X_cat_encoded = pd.get_dummies(X_cat, drop_first=True)

# Unir numericas + categoricas

X = pd.concat([X_num, X_cat_encoded], axis=1)

print("Shape X despues de encoding:", X.shape)
print("X head: ", X.head())
print("Target distribution:")
print(y.value_counts(normalize=True))

# Escalar SOLO numericas
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)

X_num_scaled_df = pd.DataFrame(
    X_num_scaled,
    columns=behavior_features,
    index=X.index
)

# Reemplazar numericas por escaladas
X_final = pd.concat([X_num_scaled_df, X_cat_encoded], axis=1)

print("Shape final X:", X_final.shape)

# Guardar dataset listo
out_df = X_final.copy()
out_df[target] = y.values

out_df.to_parquet("../../data/processed/customers_classification_ready.parquet", index=False)

print("Dataset de clasificacion guardado correctamente")
