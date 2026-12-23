
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Load encoded dataset
df = pd.read_csv("encoded_bodyfat.csv")

print("Original Dataset Shape:", df.shape)

# Step 2: Separate target and input features
y = df["BodyFat"]

# Density is excluded because BodyFat is calculated
# directly from Density. Using it causes data leakage.
X = df.drop(
    columns=["BodyFat", "Density", "ID"],
    errors="ignore"
)

# Keep numeric features only
X = X.select_dtypes(include=np.number)

print("\nInput Features:", X.columns.tolist())

# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Step 4: Standardize numerical features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 5: Create models folder
os.makedirs("models", exist_ok=True)

# Step 6: Save scaler and feature names
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

# Step 7: Save processed data
np.save("models/X_train_scaled.npy", X_train_scaled)
np.save("models/X_test_scaled.npy", X_test_scaled)
np.save("models/y_train.npy", y_train.to_numpy())
np.save("models/y_test.npy", y_test.to_numpy())

print("\nScaling Completed Successfully!")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Number of Features:", X_train.shape[1])
