
import pandas as pd

# Load dataset
df = pd.read_csv("bodyfat.csv")

print("Original Shape:", df.shape)

# 1. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Remove missing values
df = df.dropna()

# 3. Remove duplicate rows
df = df.drop_duplicates()

# 4. Filter unrealistic BodyFat values
df = df[(df["BodyFat"] >= 0) & (df["BodyFat"] <= 60)]

# 5. Display cleaned dataset
print("\nCleaned Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

# 6. Save cleaned dataset
df.to_csv("cleaned_bodyfat.csv", index=False)

print("\nCleaned dataset saved successfully!")
