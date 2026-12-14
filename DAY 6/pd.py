import pandas as pd

# 1. Load data from a CSV file into a DataFrame
df = pd.read_csv("sales_data.csv")

# 2. Inspect the data structure and summary statistics
print(df.head())      # View the first 5 rows
print(df.info())      # Check column names, data types, and missing values
print(df.describe())  # Get mean, min, max, and quartiles for numeric columns

# 3. Clean and filter data
df_clean = df.dropna()                             # Remove rows with missing values
high_sales = df_clean[df_clean["Revenue"] > 1000]  # Filter rows by condition

# 4. Group and aggregate
summary = high_sales.groupby("Region")["Revenue"].sum()
