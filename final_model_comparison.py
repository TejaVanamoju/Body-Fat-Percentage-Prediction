
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error
)

# Load test data
X_test = np.load("models/X_test_scaled.npy")
y_test = np.load("models/y_test.npy")

# Load all four models
models = {
    "Original Ridge": joblib.load("models/ridge_model.pkl"),
    "Original Lasso": joblib.load("models/lasso_model.pkl"),
    "Tuned Ridge": joblib.load("models/tuned_ridge_model.pkl"),
    "Tuned Lasso": joblib.load("models/tuned_lasso_model.pkl")
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    mape = mean_absolute_percentage_error(
        y_test, predictions
    ) * 100

    results.append({
        "Model": name,
        "R2 Score": r2,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE (%)": mape
    })

# Display comparison
results_df = pd.DataFrame(results)

print("\n----- FINAL MODEL COMPARISON -----")
print(results_df.round(4).to_string(index=False))

# Select best model based on test R2
best_index = results_df["R2 Score"].idxmax()
best_name = results_df.loc[best_index, "Model"]

print("\nBest Model:", best_name)

# Save comparison
results_df.to_csv("final_model_results.csv", index=False)

# Save selected model
best_model = models[best_name]

joblib.dump(best_model, "models/best_model.pkl")

print("\nBest model saved successfully!")

