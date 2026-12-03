
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# PART 1: Load dataset
df = pd.read_csv("dataset/financial_data.csv")

# PART 2: Dataset information
print("\n--- DATASET INFORMATION ---")
df.info()

# PART 3: Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# PART 4: Risk profile distribution
print("\n--- RISK PROFILE DISTRIBUTION ---")
print(df["risk_profile"].value_counts())

# PART 5: Duplicate check
print("\nDuplicate records:", df.duplicated().sum())

# PART 6: Missing value check
print("\nMissing values:")
print(df.isnull().sum())

# PART 7: Risk profile bar chart
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="risk_profile")
plt.title("Risk Profile Distribution")
plt.xlabel("Risk Profile")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("dataset/risk_profile_distribution.png")
plt.show()

# PART 8: Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=False)
plt.title("Financial Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("dataset/correlation_heatmap.png")
plt.show()

print("\nDataset exploration completed!")

