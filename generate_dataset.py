
import numpy as np
import pandas as pd

# ==========================================
# 1. INITIAL SETTINGS
# ==========================================

np.random.seed(42)

# Number of financial records
n = 10000

# ==========================================
# 2. GENERATE USER FINANCIAL INFORMATION
# ==========================================

# User age
age = np.random.randint(21, 61, n)

# Monthly income in INR
monthly_income = np.random.randint(15000, 200001, n)

# Monthly expenses
expense_ratio = np.random.uniform(0.30, 0.85, n)

monthly_expenses = (
    monthly_income * expense_ratio
).astype(int)

# Existing savings balance
savings_balance = np.random.randint(
    0, 1500001, n
)

# Credit score (300-850)
credit_score = np.random.randint(300, 851, n)

# Total outstanding debt
total_debt = np.random.randint(
    0, 1500001, n
)

# Monthly EMI
emi_ratio = np.random.uniform(0, 0.40, n)

monthly_emi = (
    monthly_income * emi_ratio
).astype(int)

# Emergency fund coverage in months
emergency_fund_months = np.random.uniform(
    0, 12, n
).round(1)

# Risk tolerance
risk_tolerance = np.random.choice(
    ["Conservative", "Moderate", "Aggressive"],
    n,
    p=[0.35, 0.45, 0.20]
)

# Investment horizon
investment_horizon_years = np.random.randint(
    1, 31, n
)

# Employment status
employment_status = np.random.choice(
    ["Salaried", "Self-employed", "Business"],
    n,
    p=[0.60, 0.25, 0.15]
)

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

# Debt-to-income ratio
debt_to_income = (
    monthly_emi / monthly_income
) * 100

# Savings rate
savings_rate = (
    (monthly_income - monthly_expenses)
    / monthly_income
) * 100

# Expense ratio
expense_percentage = (
    monthly_expenses / monthly_income
) * 100

# Monthly balance after expenses and EMI
remaining_balance = (
    monthly_income - monthly_expenses - monthly_emi
)

# ==========================================
# 4. CREATE RISK PROFILE TARGET
# ==========================================

# Encode stated risk preference
risk_score = pd.Series(risk_tolerance).map({
    "Conservative": 0,
    "Moderate": 1,
    "Aggressive": 2
}).values

# Financial capacity score
capacity_score = (
    (emergency_fund_months >= 6) * 1.5
    + (debt_to_income < 20) * 1.5
    + (savings_rate >= 20) * 1.5
    + (credit_score >= 700) * 0.5
    + (investment_horizon_years >= 7) * 1.0
    + (employment_status == "Salaried") * 0.3
)

# Combined score
combined_score = (
    risk_score
    + capacity_score
    + np.random.normal(0, 0.45, n)
)

# Assign risk profile
risk_profile = np.where(
    combined_score < 2.2,
    "Conservative",
    np.where(
        combined_score < 4.5,
        "Moderate",
        "Aggressive"
    )
)

# ==========================================
# 5. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame({
    "age": age,
    "monthly_income": monthly_income,
    "monthly_expenses": monthly_expenses,
    "savings_balance": savings_balance,
    "credit_score": credit_score,
    "total_debt": total_debt,
    "monthly_emi": monthly_emi,
    "emergency_fund_months": emergency_fund_months,
    "risk_tolerance": risk_tolerance,
    "investment_horizon_years": investment_horizon_years,
    "employment_status": employment_status,
    "debt_to_income": debt_to_income.round(2),
    "savings_rate": savings_rate.round(2),
    "expense_percentage": expense_percentage.round(2),
    "remaining_balance": remaining_balance,
    "risk_profile": risk_profile
})

# ==========================================
# 6. SAVE DATASET
# ==========================================

df.to_csv(
    "dataset/financial_data.csv",
    index=False
)

# ==========================================
# 7. DISPLAY DATASET INFORMATION
# ==========================================

print("\n====================================")
print("FINANCIAL DATASET GENERATED SUCCESSFULLY")
print("====================================")

print("\nTotal Records:", len(df))

print("\nTotal Columns:", len(df.columns))

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nRisk Profile Distribution:")
print(df["risk_profile"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset saved at:")
print("dataset/financial_data.csv")

print("\n====================================")
