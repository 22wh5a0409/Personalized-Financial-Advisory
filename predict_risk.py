
import pandas as pd
import joblib

# 1. Load the trained model and preprocessor
model = joblib.load("models/strong_conservative_focus_model.joblib")
preprocessor = joblib.load("models/preprocessor.joblib")

print("Financial Risk Prediction System")
print("--------------------------------")

# 2. Collect customer information
age = int(input("Enter your age: "))
monthly_income = float(input("Enter your monthly income (Rs.): "))
monthly_expenses = float(input("Enter your monthly expenses (Rs.): "))
savings_balance = float(input("Enter your savings balance (Rs.): "))
credit_score = int(input("Enter your credit score: "))
total_debt = float(input("Enter your total debt (Rs.): "))
monthly_emi = float(input("Enter your monthly EMI (Rs.): "))
emergency_fund_months = float(input("Enter emergency fund (months): "))

print("\nRisk Tolerance:")
print("1. Conservative")
print("2. Moderate")
print("3. Aggressive")

risk_choice = input("Choose your risk tolerance (1/2/3): ")

risk_mapping = {
    "1": "Conservative",
    "2": "Moderate",
    "3": "Aggressive"
}

if risk_choice not in risk_mapping:
    raise ValueError("Invalid risk tolerance choice.")

risk_tolerance = risk_mapping[risk_choice]

investment_horizon_years = int(
    input("Enter your investment horizon in years: ")
)

print("\nEmployment Status:")
print("1. Salaried")
print("2. Self-employed")
print("3. Unemployed")

employment_choice = input("Choose employment status (1/2/3): ")

employment_mapping = {
    "1": "Salaried",
    "2": "Self-employed",
    "3": "Unemployed"
}

if employment_choice not in employment_mapping:
    raise ValueError("Invalid employment status choice.")

employment_status = employment_mapping[employment_choice]

# 3. Calculate additional financial features
if monthly_income > 0:
    debt_to_income = monthly_emi / monthly_income
    savings_rate = (
        (monthly_income - monthly_expenses) / monthly_income
    )
    expense_percentage = monthly_expenses / monthly_income
else:
    raise ValueError("Monthly income must be greater than zero.")

remaining_balance = monthly_income - monthly_expenses - monthly_emi

# 4. Prepare customer data
customer_data = pd.DataFrame([{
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
    "debt_to_income": debt_to_income,
    "savings_rate": savings_rate,
    "expense_percentage": expense_percentage,
    "remaining_balance": remaining_balance
}])

# 5. Apply the saved preprocessing
processed_array = preprocessor.transform(customer_data)

processed_data = pd.DataFrame(
    processed_array,
    columns=model.feature_names_in_
)

# 6. Predict risk profile
prediction = model.predict(processed_data)[0]

print("\n--------------------------------")
print("FINANCIAL RISK ASSESSMENT")
print("--------------------------------")
print("Predicted Risk Profile:", prediction)

# 7. Display prediction probabilities
probabilities = model.predict_proba(processed_data)[0]

print("\nPrediction Probabilities:")

for profile, probability in zip(model.classes_, probabilities):
    print(f"{profile}: {probability * 100:.2f}%")

print("--------------------------------")
print("Assessment completed.")
print("This is an educational prototype, not financial advice.")
