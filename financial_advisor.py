
import pandas as pd
import joblib

from investment_allocation import generate_investment_allocation


# ==========================================
# 1. LOAD TRAINED MODEL AND PREPROCESSOR
# ==========================================

model = joblib.load(
    "models/strong_conservative_focus_model.joblib"
)

preprocessor = joblib.load(
    "models/preprocessor.joblib"
)


# ==========================================
# 2. COLLECT CUSTOMER INFORMATION
# ==========================================

def collect_customer_information():

    print("\nPERSONALIZED FINANCIAL ADVISORY SYSTEM")
    print("=" * 45)

    age = int(input("Enter your age: "))
    monthly_income = float(input("Monthly income (Rs.): "))
    monthly_expenses = float(input("Monthly expenses (Rs.): "))
    savings_balance = float(input("Savings balance (Rs.): "))
    credit_score = int(input("Credit score: "))
    total_debt = float(input("Total debt (Rs.): "))
    monthly_emi = float(input("Monthly EMI (Rs.): "))
    emergency_fund_months = float(
        input("Emergency fund coverage (months): ")
    )

    print("\nRisk Tolerance")
    print("1. Conservative")
    print("2. Moderate")
    print("3. Aggressive")

    risk_mapping = {
        "1": "Conservative",
        "2": "Moderate",
        "3": "Aggressive"
    }

    risk_choice = input("Choose risk tolerance (1/2/3): ")

    if risk_choice not in risk_mapping:
        raise ValueError("Invalid risk tolerance.")

    risk_tolerance = risk_mapping[risk_choice]

    investment_horizon_years = int(
        input("Investment horizon (years): ")
    )

    print("\nEmployment Status")
    print("1. Salaried")
    print("2. Self-employed")
    print("3. Unemployed")

    employment_mapping = {
        "1": "Salaried",
        "2": "Self-employed",
        "3": "Unemployed"
    }

    employment_choice = input("Choose employment status (1/2/3): ")

    if employment_choice not in employment_mapping:
        raise ValueError("Invalid employment status.")

    employment_status = employment_mapping[employment_choice]

    return {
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
        "employment_status": employment_status
    }


# ==========================================
# 3. PREDICT FINANCIAL RISK PROFILE
# ==========================================

def predict_risk_profile(customer):

    income = customer["monthly_income"]
    expenses = customer["monthly_expenses"]
    emi = customer["monthly_emi"]

    if income <= 0:
        raise ValueError("Income must be greater than zero.")

    customer["debt_to_income"] = emi / income
    customer["savings_rate"] = (income - expenses) / income
    customer["expense_percentage"] = expenses / income
    customer["remaining_balance"] = income - expenses - emi

    customer_df = pd.DataFrame([customer])

    processed_array = preprocessor.transform(customer_df)

    processed_data = pd.DataFrame(
        processed_array,
        columns=model.feature_names_in_
    )

    prediction = model.predict(processed_data)[0]

    probabilities = model.predict_proba(processed_data)[0]

    return prediction, probabilities


# ==========================================
# 4. GENERATE INVESTMENT ALLOCATION
# ==========================================

def generate_advisory(customer, risk_profile):

    result = generate_investment_allocation(
        monthly_income=customer["monthly_income"],
        monthly_expenses=customer["monthly_expenses"],
        monthly_emi=customer["monthly_emi"],
        savings_balance=customer["savings_balance"],
        emergency_fund_months=customer["emergency_fund_months"],
        total_debt=customer["total_debt"],
        risk_profile=risk_profile
    )

    return result


# ==========================================
# 5. DISPLAY FINAL REPORT
# ==========================================

def display_report(customer, risk_profile, probabilities, allocation):

    print("\n" + "=" * 45)
    print("PERSONALIZED FINANCIAL ADVISORY REPORT")
    print("=" * 45)

    print("\nCUSTOMER FINANCIAL DETAILS")

    print("Monthly Income: Rs.", customer["monthly_income"])
    print("Monthly Expenses: Rs.", customer["monthly_expenses"])
    print("Monthly EMI: Rs.", customer["monthly_emi"])
    print("Savings Balance: Rs.", customer["savings_balance"])

    print("\nPREDICTED RISK PROFILE")
    print(risk_profile)

    print("\nMODEL SCORES")

    for profile, probability in zip(
        model.classes_,
        probabilities
    ):
        print(f"{profile}: {probability * 100:.2f}%")

    print("\nINVESTMENT ALLOCATION RESULT")
    print("Status:", allocation["status"])
    print("Message:", allocation["message"] if "message" in allocation else "")

    if allocation["status"] == "Allocation Generated":

        print("\nProposed Monthly Investment: Rs.",
              allocation["proposed_monthly_investment"])

        print("\nAllocation Breakdown:")

        for category, amount in allocation["allocation_amounts"].items():

            percentage = allocation["allocation_percentages"][category]

            print(
                f"{category}: Rs. {amount} ({percentage}%)"
            )

    else:

        for key, value in allocation.items():

            if key not in ["status", "message"]:
                print(f"{key}: {value}")

    print("\n" + "=" * 45)
    print("Educational prototype - Not financial advice.")
    print("=" * 45)


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    customer = collect_customer_information()

    risk_profile, probabilities = predict_risk_profile(customer)

    allocation = generate_advisory(customer, risk_profile)

    display_report(
        customer,
        risk_profile,
        probabilities,
        allocation
    )
