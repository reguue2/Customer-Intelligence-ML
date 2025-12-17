from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

def get_raw_online_retail_path():
    return RAW_DIR / "online_retail_II.csv"

def get_processed_customer_dataset_path():
    return PROCESSED_DIR / "customers_supervised.parquet"
