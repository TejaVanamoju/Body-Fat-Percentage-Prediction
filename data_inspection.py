
import pandas as pd
import os

# Step 1: Load the dataset
file_path = "bodyfat.csv"

df = pd.read_csv(file_path)

# Step 2: Display first 5 rows
print("\n----- FIRST 5 ROWS -----")
print(df.head())

# Step 3: Check dataset shape
print("\n----- DATASET SHAPE -----")
print(df.shape)

# Step 4: Display column names
print("\n----- COLUMN NAMES -----")
print(df.columns.tolist())

# Step 5: Check missing values
print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

# Step 6: Check data types
print("\n----- DATA TYPES -----")
print(df.dtypes)

# Step 7: Statistical summary
print("\n----- STATISTICAL SUMMARY -----")
print(df.describe())

# Step 8: Check duplicate rows
print("\n----- DUPLICATE ROWS -----")
print(df.duplicated().sum())
