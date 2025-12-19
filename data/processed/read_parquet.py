import pandas as pd

print("Dataframe V0:")
df = pd.read_parquet("customers_supervised.parquet")
print(df.head())

print("Dataframe V1:")
df1 = pd.read_parquet("customers_classification_ready.parquet")
print(df1.head())

print("Dataframe V2:")
df2 = pd.read_parquet("customers_classification_v2.parquet")
print(df2.head())