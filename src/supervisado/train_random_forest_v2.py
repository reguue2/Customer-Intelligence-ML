import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay
)


# Cargar dataset v2
df = pd.read_parquet("../../data/processed/customers_classification_v2.parquet")

target = "will_purchase_next_period"

X = df.drop(columns=[target])
y = df[target]

print("Shape X v2:", X.shape)
print("Distribucion y:")
print(y.value_counts(normalize=True))


# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# Entrenar RandomForest
rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# Predicciones
y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

# Metricas
roc_auc = roc_auc_score(y_test, y_proba)
print("\nROC-AUC v2:", roc_auc)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Curva ROC
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("ROC Curve – RandomForest v2")
plt.show()

# Importancia de features (TOP 15)
importances = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 15 features mas importantes (v2):")
print(importances.head(15))
