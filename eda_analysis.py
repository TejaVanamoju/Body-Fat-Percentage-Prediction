
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load engineered dataset
df = pd.read_csv("engineered_bodyfat.csv")

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

sns.set_style("whitegrid")

# 1. Body Fat Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["BodyFat"], kde=True)
plt.title("Body Fat Percentage Distribution")
plt.xlabel("Body Fat Percentage")
plt.savefig("visualizations/bodyfat_distribution.png")
plt.show()

# 2. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.savefig("visualizations/age_distribution.png")
plt.show()

# 3. BMI Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["BMI"], kde=True)
plt.title("BMI Distribution")
plt.savefig("visualizations/bmi_distribution.png")
plt.show()

# 4. Abdomen Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Abdomen"], kde=True)
plt.title("Abdomen Distribution")
plt.savefig("visualizations/abdomen_distribution.png")
plt.show()

# 5. Correlation Heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(13, 9))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")
plt.show()

# 6. Feature vs BodyFat Correlation
correlation = numeric_df.corr()["BodyFat"].drop("BodyFat")
correlation = correlation.sort_values()

plt.figure(figsize=(10, 7))
correlation.plot(kind="barh")
plt.title("Feature vs Body Fat Correlation")
plt.xlabel("Correlation")
plt.tight_layout()
plt.savefig("visualizations/feature_correlation.png")
plt.show()

# 7. Body Fat by Age Group
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Age_Group", y="BodyFat")
plt.title("Body Fat by Age Group")
plt.savefig("visualizations/age_group_boxplot.png")
plt.show()

# One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=["Age_Group"],
    dtype=int
)

print("\n----- ENCODED DATASET -----")
print(df.head())

print("\nNew Dataset Shape:", df.shape)

# Save encoded dataset
df.to_csv("encoded_bodyfat.csv", index=False)

print("\nEDA and Encoding Completed Successfully!")
