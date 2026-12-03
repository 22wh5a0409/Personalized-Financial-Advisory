
from flask import Flask, render_template, request
import pandas as pd
import joblib

from investment_allocation import generate_investment_allocation

app = Flask(__name__)

# Load trained ML model and preprocessing pipeline
model = joblib.load("models/strong_conservative_focus_model.joblib")
preprocessor = joblib.load("models/preprocessor.joblib")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Collect customer financial information
        customer = {
            "age": int(request.form["age"]),
            "monthly_income": float(request.form["monthly_income"]),
            "monthly_expenses": float(request.form["monthly_expenses"]),
            "savings_balance": float(request.form["savings_balance"]),
            "credit_score": int(request.form["credit_score"]),
            "total_debt": float(request.form["total_debt"]),
            "monthly_emi": float(request.form["monthly_emi"]),
            "emergency_fund_months": float(request.form["emergency_fund_months"]),
            "risk_tolerance": request.form["risk_tolerance"],
            "investment_horizon_years": int(request.form["investment_horizon_years"]),
            "employment_status": request.form["employment_status"]
        }

        # Validate customer information
        if not 18 <= customer["age"] <= 100:
            raise ValueError("Age must be between 18 and 100.")

        if customer["monthly_income"] <= 0:
            raise ValueError("Monthly income must be greater than zero.")

        if any(
            customer[key] < 0
            for key in [
                "monthly_expenses",
                "savings_balance",
                "total_debt",
                "monthly_emi",
                "emergency_fund_months"
            ]
        ):
            raise ValueError("Financial values cannot be negative.")

        if not 300 <= customer["credit_score"] <= 900:
            raise ValueError("Credit score must be between 300 and 900.")

        if not 1 <= customer["investment_horizon_years"] <= 50:
            raise ValueError("Investment horizon must be between 1 and 50 years.")

        if customer["risk_tolerance"] not in ["Low", "Medium", "High"]:
            raise ValueError("Please select a valid risk tolerance.")

        if customer["employment_status"] not in [
            "Salaried",
            "Self-Employed",
            "Unemployed"
        ]:
            raise ValueError("Please select a valid employment status.")

        # Calculate derived financial features
        income = customer["monthly_income"]
        expenses = customer["monthly_expenses"]
        emi = customer["monthly_emi"]

        customer["debt_to_income"] = emi / income
        customer["savings_rate"] = (income - expenses) / income
        customer["expense_percentage"] = expenses / income
        customer["remaining_balance"] = income - expenses - emi

        # Convert customer data into a DataFrame
        customer_df = pd.DataFrame([customer])

        # Preprocess customer information
        processed_array = preprocessor.transform(customer_df)

        processed_data = pd.DataFrame(
            processed_array,
            columns=model.feature_names_in_
        )

        # Predict financial risk profile
        risk_profile = model.predict(processed_data)[0]

        # Get prediction scores
        probabilities = model.predict_proba(processed_data)[0]

        prediction_scores = {
            profile: round(float(probability) * 100, 2)
            for profile, probability in zip(model.classes_, probabilities)
        }

        # Generate investment allocation
        allocation = generate_investment_allocation(
            monthly_income=income,
            monthly_expenses=expenses,
            monthly_emi=emi,
            savings_balance=customer["savings_balance"],
            emergency_fund_months=customer["emergency_fund_months"],
            total_debt=customer["total_debt"],
            risk_profile=risk_profile
        )

        # Debug output: inspect the actual allocation dictionary
        print("\n========== ALLOCATION DEBUG OUTPUT ==========")
        print(allocation)
        print("=============================================\n")

        # Display results page
        return render_template(
            "result.html",
            customer=customer,
            risk_profile=risk_profile,
            prediction_scores=prediction_scores,
            allocation=allocation
        )

    except ValueError as error:

        return render_template(
            "index.html",
            error=str(error)
        )

    except Exception as error:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error="Unable to process your information. Please check your inputs."
        ), 500


if __name__ == "__main__":
    app.run(debug=True)

