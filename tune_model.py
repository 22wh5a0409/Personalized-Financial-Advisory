
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

# 1. Load the preprocessed training and testing data
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").squeeze()
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 2. Define the class weights
class_weights = {
    "Conservative": 5,
    "Moderate": 1,
    "Aggressive": 1
}

# 3. Define the hyperparameters to test
param_grid = {
    "n_estimators": [150, 200, 250, 300],
    "max_depth": [None, 15, 25],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# 4. Create the Random Forest model
rf_model = RandomForestClassifier(
    class_weight=class_weights,
    random_state=42,
    n_jobs=1
)

# 5. Configure cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# 6. Perform randomized hyperparameter search
search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_grid,
    n_iter=8,
    scoring="f1_macro",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("\nStarting Hyperparameter Tuning...")

# Only training data is used during tuning
search.fit(X_train, y_train)

# 7. Display the best parameters
print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation Macro F1:")
print(round(search.best_score_, 4))

# 8. Evaluate the best model on the test data
best_model = search.best_estimator_

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\nFinal Test Accuracy:", round(accuracy, 4))
print("Final Test Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Save the tuned model
joblib.dump(best_model, "models/tuned_random_forest_model.joblib")

# 10. Save the tuning results
results = pd.DataFrame(search.cv_results_)
results.to_csv("dataset/hyperparameter_tuning_results.csv", index=False)

print("\nTuned model saved successfully!")
print("Results saved to dataset/hyperparameter_tuning_results.csv")
