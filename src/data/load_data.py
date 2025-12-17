import pandas as pd
from ..utils.paths import get_raw_online_retail_path

def load_raw_online_retail():
    path = get_raw_online_retail_path()
    df = pd.read_csv(path)

    # Normalizar columnas
    df.columns = [c.strip().replace(" ", "") for c in df.columns]

    # Renombrar para mantener el pipeline coherente
    df = df.rename(columns={
        "Invoice": "InvoiceNo",
        "Price": "UnitPrice",
        "CustomerID": "CustomerID"  # ya no tiene espacio
    })

    # Tipos
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df = df.dropna(subset=["CustomerID"])

    df["CustomerID"] = df["CustomerID"].astype(int)

    return df
