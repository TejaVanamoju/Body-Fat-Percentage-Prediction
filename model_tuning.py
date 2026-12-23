
import numpy as np
import joblib

from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV, KFold

# Load training data only
X_train = np.load("models/X_train_scaled.npy")
y_train = np.load("models/y_train.npy")

# 5-fold cross-validation
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Ridge hyperparameter tuning
ridge_search = GridSearchCV(
    Ridge(),
    {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]},
    cv=kf,
    scoring="neg_mean_squared_error"
)

ridge_search.fit(X_train, y_train)

# Lasso hyperparameter tuning
lasso_search = GridSearchCV(
    Lasso(max_iter=10000),
    {"alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0]},
    cv=kf,
    scoring="neg_mean_squared_error"
)

lasso_search.fit(X_train, y_train)

print("\n----- TUNING RESULTS -----")

print("Best Ridge Alpha:", ridge_search.best_params_)
print("Best Ridge CV RMSE:",
      np.sqrt(-ridge_search.best_score_))

print("\nBest Lasso Alpha:", lasso_search.best_params_)
print("Best Lasso CV RMSE:",
      np.sqrt(-lasso_search.best_score_))

# Save tuned models separately
joblib.dump(
    ridge_search.best_estimator_,
    "models/tuned_ridge_model.pkl"
)

joblib.dump(
    lasso_search.best_estimator_,
    "models/tuned_lasso_model.pkl"
)

print("\nHyperparameter tuning completed!")
