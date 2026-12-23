
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("cleaned_bodyfat.csv")

# 1. Calculate BMI
# Weight is in pounds and Height is in inches
df["BMI"] = (df["Weight"] / (df["Height"] ** 2)) * 703

# 2. Waist-to-Hip Ratio
df["WHR"] = df["Abdomen"] / df["Hip"]

# 3. Waist-to-Height Ratio
df["WHtR"] = df["Abdomen"] / (df["Height"] * 2.54)

# 4. Create Age Groups
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 29, 49, float("inf")],
    labels=["Young", "Middle", "Senior"]
)

# Display new features
print("\n----- FEATURE ENGINEERING RESULTS -----")

print(df[["Age", "BMI", "WHR", "WHtR", "Age_Group"]].head(10))

# Check new dataset shape
print("\nDataset Shape:", df.shape)

# Save engineered dataset
df.to_csv("engineered_bodyfat.csv", index=False)

print("\nFeature engineered dataset saved successfully!")
