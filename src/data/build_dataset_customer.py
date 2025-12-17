import pandas as pd
from .load_data import load_raw_online_retail
from .preprocess import preprocess_transactions
from ..features.customer_features import build_customer_features
from ..utils.paths import get_processed_customer_dataset_path, PROCESSED_DIR

def build_and_save_customer_dataset():
    df_raw = load_raw_online_retail()
    df_clean = preprocess_transactions(df_raw)

    customer_df = build_customer_features(
        df_clean,
        observation_end="2011-06-01",
        observation_months=6,
        prediction_months=2,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = get_processed_customer_dataset_path()
    customer_df.to_parquet(out_path, index=False)
    print(f"Dataset de clientes guardado en: {out_path}")
    print(customer_df.head())
    print(customer_df["will_purchase_next_period"].value_counts())
