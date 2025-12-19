import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay
)


# Cargar dataset listo
df = pd.read_parquet("../../data/processed/customers_classification_ready.parquet")

target = "will_purchase_next_period"

X = df.drop(columns=[target])
y = df[target]

print("Shape X:", X.shape)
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

print("\nTrain size:", X_train.shape[0])
print("Test size:", X_test.shape[0])

# Entrenar modelo
model = LogisticRegression(
    max_iter=1000,
)

model.fit(X_train, y_train)

# Predicciones
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]


# Metricas
roc_auc = roc_auc_score(y_test, y_proba)
print("\nROC-AUC:", roc_auc)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Curva ROC
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("ROC Curve – Logistic Regression")
plt.show()
