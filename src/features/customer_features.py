import pandas as pd
import numpy as np

def build_customer_features(df: pd.DataFrame,
                            observation_end: str = "2011-06-01",
                            observation_months: int = 6,
                            prediction_months: int = 2) -> pd.DataFrame:
    """
    Construye un dataset a nivel cliente con features de comportamiento
    y una etiqueta binaria: si compra en el periodo futuro.
    """

    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    observation_end = pd.to_datetime(observation_end)
    observation_start = observation_end - pd.DateOffset(months=observation_months)
    prediction_end = observation_end + pd.DateOffset(months=prediction_months)

    # Ventana de observacion para construir features
    obs_mask = (df["InvoiceDate"] >= observation_start) & (df["InvoiceDate"] < observation_end)
    df_obs = df[obs_mask]

    # Ventana de prediccion para el target
    pred_mask = (df["InvoiceDate"] >= observation_end) & (df["InvoiceDate"] < prediction_end)
    df_pred = df[pred_mask]

    if df_obs.empty:
        raise ValueError("Ventana de observacion vacia, revisa las fechas.")

    # Features a nivel cliente en ventana de observacion
    agg = df_obs.groupby("CustomerID").agg(
        total_spent=("LineTotal", "sum"),
        num_transactions=("InvoiceNo", "nunique"),
        total_items=("Quantity", "sum"),
        avg_basket_value=("LineTotal", "mean"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
        country=("Country", lambda x: x.value_counts().idxmax()),
    ).reset_index()

    # Recencia en dias respecto a fin de observacion
    agg["recency_days"] = (observation_end - agg["last_purchase"]).dt.days

    # Tiempo activo (lifetime) en dias
    agg["lifetime_days"] = (agg["last_purchase"] - agg["first_purchase"]).dt.days.clip(lower=0)

    # Frecuencia aproximada: transacciones / tiempo activo (evitar div/0)
    agg["frequency_per_month"] = agg["num_transactions"] / observation_months


    # Target: compro en ventana de prediccion?
    customers_with_future_purchases = df_pred["CustomerID"].unique()
    agg["will_purchase_next_period"] = agg["CustomerID"].isin(customers_with_future_purchases).astype(int)

    return agg
