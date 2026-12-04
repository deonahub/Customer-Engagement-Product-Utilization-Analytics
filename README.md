# Customer Engagement & Product Utilization Analytics for Retention Strategy

## Project Overview

This project was developed as an individual Data Science internship project at Unified Mentor.

It focuses on analyzing customer engagement, banking product utilization, customer segmentation, and churn patterns to support customer retention strategies.

The project uses Exploratory Data Analysis (EDA), machine learning, and an interactive Streamlit dashboard to understand customer behavior and predict churn risk.

## Dataset Details

- **Dataset:** European_Bank.csv
- **Total Records:** 10,000 customers
- **Total Columns:** 14
- **Target Variable:** `Exited`
  - `0` – Retained Customer
  - `1` – Churned Customer

Data quality checks found no missing values or duplicate records. IQR outliers were retained because they were considered potentially valid customer records.

## Key Analytical Findings

- Overall retention rate: **79.63%**
- Overall churn rate: **20.37%**
- Active customer retention: **85.73%**
- Inactive customer retention: **73.15%**
- Highest observed product-wise retention: **92.42%** among customers with 2 products.
- High-balance customer disengagement rate: **49.88%**

### Customer Segmentation

Four customer segments were identified:

| Customer Segment | Percentage |
|---|---:|
| Inactive Disengaged | 36.02% |
| Active Engaged | 25.88% |
| Active but Low-Product | 25.63% |
| Inactive High-Balance | 12.47% |

### Retention Strength Index (RSI)

A custom heuristic indicator was used to compare retention strength:

- Overall RSI: 46.21
- Retained Customers RSI: 48.72
- Churned Customers RSI: 36.40

RSI is a project-specific indicator, not a standard industry metric.

## Machine Learning

Three classification algorithms were trained and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

**Selected Model: Random Forest**

The model uses 10 input features and a stratified 80:20 train-test split, with StandardScaler, OneHotEncoder, and balanced class weights.

### Model Performance

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | 84.60% |
| Precision | 61.17% |
| Recall | 66.58% |
| F1-Score | 63.76% |
| ROC-AUC | 0.8595 |

The trained model and preprocessing pipeline are saved as `customer_churn_model.pkl`.

## Streamlit Dashboard

The project includes five interactive modules:

1. **Engagement vs Churn Overview** – Analyzes customer retention, churn, and activity patterns.
2. **Product Utilization Analysis** – Examines retention and churn across different product counts.
3. **High-Value Disengaged Customers** – Identifies inactive customers with high account balances.
4. **Retention Strength Analysis** – Compares aggregate RSI scores.
5. **Customer Churn Prediction** – Predicts churn probability using the trained Random Forest model.

## Project Folder Structure

```text
Customer_Churn_Dashboard/
│
├── app.py
├── README.md
├── requirements.txt
│
└── data/
    ├── European_Bank.csv
    └── customer_churn_model.pkl
```

The local virtual environment (`.venv`) is not included in the GitHub repository.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- Data Visualization
- Machine Learning
- Exploratory Data Analysis

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Customer_Churn_Dashboard
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## Project Objective

The main objective is to understand customer engagement and product utilization patterns, identify potential churn risks, and provide an interactive analytics tool to support data-driven customer retention strategies.

---

**Developed as an Individual Data Science Internship Project at Unified Mentor – 2026.**