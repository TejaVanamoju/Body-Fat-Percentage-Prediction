
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error
)
from sklearn.model_selection import learning_curve, KFold

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

# Load data
X_train = np.load("models/X_train_scaled.npy")
X_test = np.load("models/X_test_scaled.npy")
y_train = np.load("models/y_train.npy")
y_test = np.load("models/y_test.npy")

# Load models
ridge = joblib.load("models/ridge_model.pkl")
lasso = joblib.load("models/lasso_model.pkl")

models = {
    "Ridge": ridge,
    "Lasso": lasso
}

results = []
predictions = {}

# Evaluate models
for name, model in models.items():

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    predictions[name] = test_pred

    results.append({
        "Model": name,
        "Train R2": r2_score(y_train, train_pred),
        "Test R2": r2_score(y_test, test_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, test_pred)),
        "MAE": mean_absolute_error(y_test, test_pred),
        "MAPE (%)": mean_absolute_percentage_error(
            y_test, test_pred
        ) * 100
    })

results_df = pd.DataFrame(results)

print("\n----- MODEL PERFORMANCE -----")
print(results_df.round(4).to_string(index=False))

results_df.to_csv("model_results.csv", index=False)

# 1. Actual vs Predicted plots
for name, pred in predictions.items():

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, pred)
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--"
    )
    plt.xlabel("Actual Body Fat")
    plt.ylabel("Predicted Body Fat")
    plt.title(name + " - Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(
        f"visualizations/{name.lower()}_actual_vs_predicted.png"
    )
    plt.close()

# 2. Residual plots
for name, pred in predictions.items():

    residuals = y_test - pred

    plt.figure(figsize=(7, 5))
    plt.scatter(pred, residuals)
    plt.axhline(y=0, color="red", linestyle="--")
    plt.xlabel("Predicted Body Fat")
    plt.ylabel("Residuals")
    plt.title(name + " - Residual Plot")
    plt.tight_layout()
    plt.savefig(
        f"visualizations/{name.lower()}_residual_plot.png"
    )
    plt.close()

# 3. Coefficient comparison
feature_names = joblib.load("models/feature_columns.pkl")

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Ridge": ridge.coef_,
    "Lasso": lasso.coef_
})

coef_df.to_csv("coefficient_comparison.csv", index=False)

coef_df = coef_df.set_index("Feature")

coef_df.plot(kind="bar", figsize=(14, 6))
plt.title("Ridge vs Lasso Coefficient Comparison")
plt.ylabel("Coefficient")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/coefficient_comparison.png")
plt.close()

# 4. Feature importance - Ridge
importance = pd.Series(
    np.abs(ridge.coef_),
    index=feature_names
).sort_values(ascending=False)

print("\n----- TOP 7 FEATURES -----")
print(importance.head(7))

importance.head(7).sort_values().plot(
    kind="barh",
    figsize=(9, 5)
)
plt.title("Top 7 Feature Importance - Ridge")
plt.xlabel("Absolute Coefficient")
plt.tight_layout()
plt.savefig("visualizations/feature_importance.png")
plt.close()

# 5. Learning curves
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():

    sizes, train_scores, validation_scores = learning_curve(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="r2",
        train_sizes=np.linspace(0.2, 1.0, 5)
    )

    plt.figure(figsize=(7, 5))
    plt.plot(sizes, train_scores.mean(axis=1), marker="o",
             label="Training R2")
    plt.plot(sizes, validation_scores.mean(axis=1), marker="o",
             label="Validation R2")
    plt.xlabel("Training Samples")
    plt.ylabel("R2 Score")
    plt.title(name + " Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"visualizations/{name.lower()}_learning_curve.png"
    )
    plt.close()

print("\nEvaluation Completed Successfully!")
print("All evaluation graphs saved in visualizations folder.")
