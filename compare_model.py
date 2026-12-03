
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==========================================
# STEP 1: LOAD TRAINING AND TESTING DATA
# ==========================================

X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").squeeze()
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==========================================
# STEP 2: DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# STEP 3: TRAIN AND EVALUATE MODELS
# ==========================================

results = []

for model_name, model in models.items():

    print("\nTraining:", model_name)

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
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": macro_f1,
        "Conservative Recall": conservative_recall
    })

    print(model_name, "training completed!")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=["Conservative", "Moderate", "Aggressive"],
        zero_division=0
    ))

    # Save the trained model
    model_filename = model_name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{model_filename}_model.joblib"
    )

# ==========================================
# STEP 4: DISPLAY MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n==========================================")
print("MACHINE LEARNING MODEL COMPARISON")
print("==========================================")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "Macro F1": "{:.4f}".format,
            "Conservative Recall": "{:.4f}".format
        }
    )
)

# ==========================================
# STEP 5: IDENTIFY THE BEST MODEL
# ==========================================

best_model_row = results_df.loc[
    results_df["Macro F1"].idxmax()
]

print("\nBest Model Based on Macro F1:")
print(best_model_row["Model"])

# Save comparison results
results_df.to_csv(
    "dataset/model_comparison.csv",
    index=False
)

print("\nComparison results saved successfully!")
print("File: dataset/model_comparison.csv")
