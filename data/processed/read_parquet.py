import pandas as pd

df = pd.read_parquet("customers_supervised.parquet")
print(df.head())