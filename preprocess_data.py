
# ==========================================
# PERSONALIZED FINANCIAL ADVISORY SYSTEM
# DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# STEP 1: LOAD THE DATASET

df = pd.read_csv("dataset/financial_data.csv")

print("\nOriginal Dataset Shape:", df.shape)

# STEP 2: CHECK AND REMOVE DUPLICATES

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

# STEP 3: SEPARATE FEATURES AND TARGET

X = df.drop("risk_profile", axis=1)
y = df["risk_profile"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# STEP 4: IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

# STEP 5: SPLIT DATA INTO TRAINING AND TESTING SETS

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# STEP 6: CREATE PREPROCESSING PIPELINE

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# STEP 7: FIT ON TRAINING DATA AND TRANSFORM BOTH SETS

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

# STEP 8: GET PROCESSED FEATURE NAMES

feature_names = preprocessor.get_feature_names_out()

# Convert processed arrays into DataFrames

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

# STEP 9: SAVE PROCESSED DATA

X_train_df.to_csv("dataset/X_train.csv", index=False)
X_test_df.to_csv("dataset/X_test.csv", index=False)

y_train.to_csv("dataset/y_train.csv", index=False)
y_test.to_csv("dataset/y_test.csv", index=False)

# STEP 10: SAVE PREPROCESSOR

joblib.dump(preprocessor, "models/preprocessor.joblib")

# STEP 11: DISPLAY RESULTS

print("\n======================================")
print("DATA PREPROCESSING COMPLETED")
print("======================================")

print("\nProcessed Training Shape:", X_train_df.shape)
print("Processed Testing Shape:", X_test_df.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nSaved Files:")
print("dataset/X_train.csv")
print("dataset/X_test.csv")
print("dataset/y_train.csv")
print("dataset/y_test.csv")
print("models/preprocessor.joblib")

print("\n======================================")
