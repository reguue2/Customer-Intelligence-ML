import pandas as pd

def preprocess_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Eliminar facturas de cancelacion (InvoiceNo empieza por 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # Filtrar cantidades y precios no validos
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    # Crear columna de importe total de linea
    df["LineTotal"] = df["Quantity"] * df["UnitPrice"]

    return df
