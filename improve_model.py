
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==========================================
# STEP 1: LOAD DATA
# ==========================================

X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").squeeze()
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# STEP 2: DEFINE DIFFERENT CLASS WEIGHTS
# ==========================================

class_weights = {
    "Balanced": "balanced",

    "More Conservative Focus": {
        "Conservative": 3,
        "Moderate": 1,
        "Aggressive": 1
    },

    "Strong Conservative Focus": {
        "Conservative": 5,
        "Moderate": 1,
        "Aggressive": 1
    }
}

# ==========================================
# STEP 3: TRAIN DIFFERENT MODELS
# ==========================================

results = []

for weight_name, weight_value in class_weights.items():

    print("\n================================")
    print("Training:", weight_name)
    print("================================")

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight=weight_value,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=["Conservative", "Moderate", "Aggressive"],
        output_dict=True,
        zero_division=0
    )

    conservative_recall = report["Conservative"]["recall"]

    results.append({
        "Model": weight_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": macro_f1,
        "Conservative Recall": conservative_recall
    })

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=["Conservative", "Moderate", "Aggressive"],
        zero_division=0
    ))

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Conservative Recall:", round(conservative_recall, 4))

    # Save each experimental model
    filename = weight_name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}_model.joblib"
    )

# ==========================================
# STEP 4: COMPARE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========================================")
print("RANDOM FOREST CLASS WEIGHT COMPARISON")
print("========================================")

print(results_df.to_string(index=False))

results_df.to_csv(
    "dataset/class_weight_comparison.csv",
    index=False
)

print("\nResults saved successfully!")
print("File: dataset/class_weight_comparison.csv")
