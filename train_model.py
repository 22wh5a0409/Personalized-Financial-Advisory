import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)
# STEP 1: LOAD PREPROCESSED DATA

X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").squeeze()
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("Training Labels Shape:", y_train.shape)
print("Testing Labels Shape:", y_test.shape)
# STEP 2: CREATE RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
# STEP 3: TRAIN THE MODEL

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")
# STEP 4: MAKE PREDICTIONS

y_pred = model.predict(X_test)

print("\nPredictions Generated Successfully!")
# STEP 5: MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)

print("\n====================================")
print("MODEL EVALUATION RESULTS")
print("====================================")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["Conservative", "Moderate", "Aggressive"],
        zero_division=0
    )
)

print(
    "\nMacro F1 Score:",
    round(f1_score(y_test, y_pred, average="macro"), 4)
)
# STEP 6: CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Conservative", "Moderate", "Aggressive"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Conservative", "Moderate", "Aggressive"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig("dataset/confusion_matrix.png")

plt.show()
# STEP 7: FEATURE IMPORTANCE

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Financial Features")
plt.tight_layout()

plt.savefig("dataset/feature_importance.png")

plt.show()
# STEP 8: SAVE TRAINED MODEL

joblib.dump(model, "models/risk_profile_model.joblib")

print("\n====================================")
print("MODEL SAVED SUCCESSFULLY")
print("====================================")

print("Saved at: models/risk_profile_model.joblib")
