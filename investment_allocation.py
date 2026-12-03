
def generate_investment_allocation(
    monthly_income,
    monthly_expenses,
    monthly_emi,
    savings_balance,
    emergency_fund_months,
    total_debt,
    risk_profile
):
    """
    Generate an illustrative investment allocation.
    This is an educational prototype, not financial advice.
    """

    # 1. Validate financial inputs
    if monthly_income <= 0:
        raise ValueError("Monthly income must be greater than zero.")

    if min(
        monthly_expenses,
        monthly_emi,
        savings_balance,
        emergency_fund_months,
        total_debt
    ) < 0:
        raise ValueError("Financial values cannot be negative.")

    if monthly_expenses + monthly_emi > monthly_income:
        return {
            "status": "Not Ready",
            "message": (
                "Your expenses and EMI consume your monthly income. "
                "Focus on improving cash flow before investing."
            )
        }

    # 2. Calculate monthly remaining balance
    remaining_balance = (
        monthly_income - monthly_expenses - monthly_emi
    )

    # 3. Calculate emergency fund requirement
    required_emergency_fund = monthly_expenses * 6

    # 4. Check emergency savings
    if savings_balance < required_emergency_fund:
        shortage = required_emergency_fund - savings_balance

        return {
            "status": "Build Emergency Fund",
            "message": (
                "Build your emergency savings before starting "
                "the proposed investment allocation."
            ),
            "monthly_remaining_balance": round(remaining_balance, 2),
            "required_emergency_fund": round(required_emergency_fund, 2),
            "current_savings": round(savings_balance, 2),
            "emergency_fund_shortage": round(shortage, 2)
        }

    # 5. Check high debt relative to annual income
    if total_debt > monthly_income * 12:
        return {
            "status": "Review Debt",
            "message": (
                "Your total debt exceeds one year of income. "
                "Review repayment priorities before investing."
            ),
            "monthly_remaining_balance": round(remaining_balance, 2)
        }

    # 6. Define illustrative allocations
    allocation_profiles = {
        "Conservative": {
            "Stocks": 10,
            "Mutual Funds": 20,
            "Bonds": 30,
            "Gold": 10,
            "Fixed Deposits": 30
        },

        "Moderate": {
            "Stocks": 25,
            "Mutual Funds": 30,
            "Bonds": 20,
            "Gold": 10,
            "Fixed Deposits": 15
        },

        "Aggressive": {
            "Stocks": 40,
            "Mutual Funds": 35,
            "Bonds": 10,
            "Gold": 10,
            "Fixed Deposits": 5
        }
    }

    if risk_profile not in allocation_profiles:
        raise ValueError("Invalid risk profile.")

    # 7. Calculate proposed monthly investment amount
    investment_amount = remaining_balance * 0.50

    allocation = allocation_profiles[risk_profile]

    # 8. Calculate category-wise amounts
    allocation_amounts = {}

    for category, percentage in allocation.items():
        allocation_amounts[category] = round(
            investment_amount * percentage / 100,
            2
        )

    # 9. Return results
    return {
        "status": "Allocation Generated",
        "risk_profile": risk_profile,
        "monthly_remaining_balance": round(remaining_balance, 2),
        "proposed_monthly_investment": round(investment_amount, 2),
        "allocation_percentages": allocation,
        "allocation_amounts": allocation_amounts,
        "note": (
            "Illustrative educational allocation only. "
            "Not personalized or regulated financial advice."
        )
    }


# 10. Test the allocation engine
if __name__ == "__main__":

    result = generate_investment_allocation(
        monthly_income=50000,
        monthly_expenses=35000,
        monthly_emi=1500,
        savings_balance=250000,
        emergency_fund_months=7,
        total_debt=30000,
        risk_profile="Moderate"
    )

    print("\nINVESTMENT ALLOCATION RESULTS")
    print("--------------------------------")

    for key, value in result.items():
        print(f"{key}: {value}")
