# Personalized Financial Advisory System

A Machine Learning-Based Personalized Financial Advisory System developed using Python, Flask, and Scikit-learn. The application predicts an individual's investment risk profile and generates an illustrative investment allocation based on their financial information.

## Project Overview

The Personalized Financial Advisory System helps users understand their investment risk profile based on financial factors such as income, expenses, savings, credit score, existing debt, monthly EMI, risk tolerance, and investment horizon.

A trained Machine Learning model classifies users into one of three investor categories:

- Conservative
- Moderate
- Aggressive

Based on the predicted risk profile and financial eligibility checks, the application provides an illustrative allocation across different investment categories.

## Key Features

- Financial information input through a web application.
- Machine Learning-based investor risk classification.
- Risk probability visualization.
- Emergency fund assessment.
- Debt and cash-flow eligibility checks.
- Illustrative investment allocation.
- Interactive investment allocation pie chart.
- Explanations of different investment categories.
- Input validation and error handling.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Interactive Charts | Chart.js |
| Frontend | HTML, CSS, JavaScript |
| Model Storage | Joblib |

## Machine Learning Approach

The project uses a Random Forest Classifier to predict the investor's risk profile.

The workflow includes:

1. Synthetic financial dataset generation.
2. Exploratory Data Analysis (EDA).
3. Data preprocessing and categorical encoding.
4. Training and comparison of multiple ML models.
5. Hyperparameter tuning.
6. Risk profile prediction.
7. Investment allocation generation.

### Model Performance

The selected tuned Random Forest model achieved the following results on the project's test dataset:

- Accuracy: 88.15%
- Macro F1-score: 0.8068
- Conservative class recall: 0.67

These results are based on a synthetic dataset and should not be interpreted as evidence of real-world financial prediction accuracy.

## Investment Categories

The application illustrates allocations across:

- Stocks
- Mutual Funds
- Bonds
- Gold
- Fixed Deposits

The allocation percentages depend on the predicted risk profile and are illustrative rather than personalized or regulated investment recommendations.

## Project Structure

```text
Personalized-Financial-Advisory/
│
├── dataset/
│   ├── financial_data.csv
│   ├── risk_profile_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── models/
│   ├── preprocessor.joblib
│   ├── strong_conservative_focus_model.joblib
│   └── other trained models
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── css/
│   └── js/
│
├── screenshots/
│
├── generate_dataset.py
├── explore_dataset.py
├── preprocess_data.py
├── train_model.py
├── compare_model.py
├── improve_model.py
├── tune_model.py
├── predict_risk.py
├── investment_allocation.py
├── financial_advisor.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/22wh5a0409/Personalized-Financial-Advisory.git
```

Replace `YOUR-GITHUB-USERNAME` with your GitHub username.

### 2. Navigate to the project directory

```bash
cd Personalized-Financial-Advisory
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask application

```bash
python app.py
```

### 7. Open the application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Application Screenshots

### 1. Home Page
The home page allows users to enter their financial information for risk assessment.

![Home Page](screenshots/home-page.png)

### 2. Risk Profile Prediction
Displays the predicted investor category and the probability scores for Conservative, Moderate, and Aggressive profiles.

![Risk Profile Prediction](screenshots/risk-profile-prediction.png)

### 3. Investment Allocation Pie Chart
Visual representation of the proposed investment allocation across different investment categories.

![Investment Allocation Pie Chart](screenshots/investment-pie-chart.png)

### 4. Investment Distribution Details
Displays the proposed investment amounts and percentage distribution across Stocks, Mutual Funds, Bonds, Gold, and Fixed Deposits.

![Investment Distribution Details](screenshots/investment-distribution-table.png)

### Home Page

![Home Page](screenshots/home-page.png)

### Investment Allocation Results

![Investment Results](screenshots/investment-results.png)

### Financial Assessment

![Financial Assessment](screenshots/financial-assessment.png)

## Important Disclaimer

This project is an educational machine learning prototype developed using synthetic financial data. Its risk classifications and investment allocations are illustrative only and must not be treated as professional financial advice or used as the sole basis for investment decisions.

## Future Enhancements

- Integration with real-world financial datasets.
- Improved risk assessment and model validation.
- Dynamic investment allocation strategies.
- User authentication and personalized dashboards.
- Database integration and deployment to a cloud platform.

## Author

Developed as a Machine Learning and Web Application project using Python and Flask.