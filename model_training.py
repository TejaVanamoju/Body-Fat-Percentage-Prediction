
import numpy as np
import os
import joblib

from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score

# Load preprocessed data
X_train = np.load("models/X_train_scaled.npy")
X_test = np.load("models/X_test_scaled.npy")
y_train = np.load("models/y_train.npy")
y_test = np.load("models/y_test.npy")

# 1. Create Ridge Regression model
ridge_model = Ridge(alpha=1.0)

# 2. Create Lasso Regression model
lasso_model = Lasso(alpha=0.1, max_iter=10000)

# 3. Train Ridge
ridge_model.fit(X_train, y_train)

# 4. Train Lasso
lasso_model.fit(X_train, y_train)

# 5. 5-Fold Cross Validation
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Ridge Cross Validation
ridge_scores = cross_val_score(
    ridge_model,
    X_train,
    y_train,
    cv=kf,
    scoring="neg_mean_squared_error"
)

# Lasso Cross Validation
lasso_scores = cross_val_score(
    lasso_model,
    X_train,
    y_train,
    cv=kf,
    scoring="neg_mean_squared_error"
)

# Convert negative MSE into RMSE
ridge_rmse = np.sqrt(-ridge_scores)
lasso_rmse = np.sqrt(-lasso_scores)

# Display results
print("\n----- RIDGE REGRESSION -----")
print("Alpha:", ridge_model.alpha)
print("CV RMSE Mean:", ridge_rmse.mean())
print("CV RMSE Std:", ridge_rmse.std())

print("\n----- LASSO REGRESSION -----")
print("Alpha:", lasso_model.alpha)
print("CV RMSE Mean:", lasso_rmse.mean())
print("CV RMSE Std:", lasso_rmse.std())

# Save trained models
os.makedirs("models", exist_ok=True)

joblib.dump(ridge_model, "models/ridge_model.pkl")
joblib.dump(lasso_model, "models/lasso_model.pkl")

print("\nBoth Models Trained Successfully!")
print("Models saved inside models folder.")
