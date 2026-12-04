
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Engagement & Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 2. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    h1, h2, h3 {
        color: #17365D;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #e5eaf2;
    }

    [data-testid="stSidebar"] {
        background-color: #edf2f8;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = DATA_DIR / "customer_churn_model.pkl"
DATA_PATH = DATA_DIR / "European_Bank.csv"

HIGH_BALANCE_THRESHOLD = 127644.24

# =====================================================
# 4. LOAD DATASET AND MODEL
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model_bundle = load_model()

# =====================================================
# 5. MODEL HELPERS
# =====================================================

FEATURE_COLUMNS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]


def find_predictor(obj):
    """Find the saved prediction pipeline inside the model bundle."""

    if hasattr(obj, "predict_proba"):
        return obj

    if isinstance(obj, dict):
        for value in obj.values():
            result = find_predictor(value)
            if result is not None:
                return result

    return None


def get_bundle_value(bundle, possible_keys, default=None):
    """Read a value using possible saved bundle key names."""

    if isinstance(bundle, dict):
        for key in possible_keys:
            if key in bundle:
                return bundle[key]

    return default


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Customer Analytics")
st.sidebar.write("Retention Strategy Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Engagement vs Churn Overview",
        "Product Utilization Analysis",
        "High-Value Disengaged Customers",
        "Retention Strength Analysis",
        "Customer Churn Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Customer Engagement & Product Utilization Analytics")

# =====================================================
# 7. DASHBOARD HEADER
# =====================================================

st.title("Customer Engagement & Product Utilization Analytics")

st.write(
    "Analyze customer behavior, product utilization, "
    "retention patterns and churn risk using data analytics "
    "and machine learning."
)

# =====================================================
# MODULE 1: ENGAGEMENT VS CHURN OVERVIEW
# =====================================================

if page == "Engagement vs Churn Overview":

    st.header("1. Engagement vs Churn Overview")

    st.write(
        "Explore customer retention, churn and engagement patterns."
    )

    st.sidebar.subheader("Overview Filters")

    geography_filter = st.sidebar.multiselect(
        "Geography",
        options=sorted(df["Geography"].dropna().unique()),
        default=sorted(df["Geography"].dropna().unique())
    )

    activity_filter = st.sidebar.selectbox(
        "Activity Status",
        ["All", "Active", "Inactive"]
    )

    filtered_df = df[
        df["Geography"].isin(geography_filter)
    ].copy()

    if activity_filter == "Active":
        filtered_df = filtered_df[
            filtered_df["IsActiveMember"] == 1
        ]

    elif activity_filter == "Inactive":
        filtered_df = filtered_df[
            filtered_df["IsActiveMember"] == 0
        ]

    if filtered_df.empty:

        st.warning("No customers match the selected filters.")

    else:

        total = len(filtered_df)
        retained = (filtered_df["Exited"] == 0).sum()
        churned = (filtered_df["Exited"] == 1).sum()

        churn_rate = churned / total * 100
        retention_rate = retained / total * 100

        active = (filtered_df["IsActiveMember"] == 1).sum()
        inactive = (filtered_df["IsActiveMember"] == 0).sum()

        st.subheader("Customer Performance Indicators")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", f"{total:,}")
        c2.metric("Retained Customers", f"{retained:,}")
        c3.metric("Churned Customers", f"{churned:,}")
        c4.metric("Churn Rate", f"{churn_rate:.2f}%")

        c5, c6 = st.columns(2)

        c5.metric("Retention Rate", f"{retention_rate:.2f}%")
        c6.metric("Active Customers", f"{active:,}")

        st.metric("Inactive Customers", f"{inactive:,}")

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Customer Retention vs Churn")

            status_data = pd.DataFrame({
                "Status": ["Retained", "Churned"],
                "Customers": [retained, churned]
            })

            st.bar_chart(status_data.set_index("Status"))

        with col2:
            st.subheader("Active vs Inactive Customers")

            activity_data = pd.DataFrame({
                "Activity": ["Active", "Inactive"],
                "Customers": [active, inactive]
            })

            st.bar_chart(activity_data.set_index("Activity"))

        st.subheader("Retention by Activity Status")

        activity_retention = (
            filtered_df.groupby("IsActiveMember")["Exited"]
            .apply(lambda x: (x == 0).mean() * 100)
            .reset_index()
        )

        activity_retention["Activity Status"] = (
            activity_retention["IsActiveMember"]
            .map({1: "Active", 0: "Inactive"})
        )

        activity_retention = activity_retention.rename(
            columns={"Exited": "Retention Rate (%)"}
        )

        activity_retention = activity_retention[
            ["Activity Status", "Retention Rate (%)"]
        ]

        st.bar_chart(
            activity_retention.set_index("Activity Status")
        )

        st.dataframe(
            activity_retention.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "This comparison helps identify differences in retention "
            "between active and inactive customers. It does not establish causation."
        )

# =====================================================
# MODULE 2: PRODUCT UTILIZATION ANALYSIS
# =====================================================

elif page == "Product Utilization Analysis":

    st.header("2. Product Utilization Impact Analysis")

    st.write(
        "Understand how the number of banking products used "
        "by customers relates to retention and churn."
    )

    product_counts = (
        df["NumOfProducts"].value_counts().sort_index()
    )

    product_distribution = product_counts.reset_index()
    product_distribution.columns = [
        "Number of Products", "Customers"
    ]

    st.subheader("Customer Distribution by Number of Products")

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(
            product_distribution.set_index("Number of Products")
        )

    with col2:
        st.dataframe(
            product_distribution,
            use_container_width=True,
            hide_index=True
        )

    product_analysis = (
        df.groupby("NumOfProducts")
        .agg(
            Total_Customers=("Exited", "count"),
            Retained_Customers=("Exited", lambda x: (x == 0).sum()),
            Churned_Customers=("Exited", lambda x: (x == 1).sum())
        )
        .reset_index()
    )

    product_analysis["Retention Rate (%)"] = (
        product_analysis["Retained_Customers"]
        / product_analysis["Total_Customers"] * 100
    )

    product_analysis["Churn Rate (%)"] = (
        product_analysis["Churned_Customers"]
        / product_analysis["Total_Customers"] * 100
    )

    product_analysis = product_analysis.round(2)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Product-wise Retention Rate")

        st.bar_chart(
            product_analysis.set_index("NumOfProducts")[
                ["Retention Rate (%)"]
            ]
        )

    with col2:
        st.subheader("Product-wise Churn Rate")

        st.bar_chart(
            product_analysis.set_index("NumOfProducts")[
                ["Churn Rate (%)"]
            ]
        )

    st.subheader("Detailed Product Utilization Statistics")

    st.dataframe(
        product_analysis,
        use_container_width=True,
        hide_index=True
    )

    best_group = product_analysis.loc[
        product_analysis["Retention Rate (%)"].idxmax()
    ]

    st.info(
        f"The highest observed retention is "
        f"{best_group['Retention Rate (%)']:.2f}% "
        f"among customers using "
        f"{int(best_group['NumOfProducts'])} products."
    )

    st.warning(
        "The 3-product and 4-product groups contain relatively "
        "few customers. Their rates should be interpreted carefully."
    )

    st.caption(
        "Product utilization and retention may be associated, "
        "but this analysis does not establish causation."
    )

# =====================================================
# MODULE 3: HIGH-VALUE DISENGAGED CUSTOMERS
# =====================================================

elif page == "High-Value Disengaged Customers":

    st.header("3. High-Value Disengaged Customer Detector")

    st.write(
        "Identify inactive customers with high account balances "
        "who may require retention attention."
    )

    st.caption(
        f"High-balance threshold: ₹{HIGH_BALANCE_THRESHOLD:,.2f} "
        "(75th percentile from the completed analysis)"
    )

    # Identify high-balance customers

    high_balance_df = df[
        df["Balance"] >= HIGH_BALANCE_THRESHOLD
    ].copy()

    inactive_high_balance = high_balance_df[
        high_balance_df["IsActiveMember"] == 0
    ].copy()

    total_high_balance = len(high_balance_df)
    total_inactive_high = len(inactive_high_balance)

    disengagement_rate = (
        total_inactive_high / total_high_balance * 100
        if total_high_balance else 0
    )

    # KPI cards including the threshold

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "High-Balance Threshold (75th Percentile)",
        f"₹{HIGH_BALANCE_THRESHOLD:,.2f}"
    )

    col2.metric(
        "High-Balance Customers",
        f"{total_high_balance:,}"
    )

    col3.metric(
        "Inactive High-Balance Customers",
        f"{total_inactive_high:,}"
    )

    col4.metric(
        "High-Balance Disengagement Rate",
        f"{disengagement_rate:.2f}%"
    )

    st.divider()

    st.subheader("Explore Disengaged Customers")

    col1, col2 = st.columns(2)

    with col1:
        geography = st.selectbox(
            "Filter by Geography",
            ["All"] + sorted(
                inactive_high_balance["Geography"].dropna().unique().tolist()
            )
        )

    with col2:
        churn_status = st.selectbox(
            "Filter by Churn Status",
            ["All", "Retained", "Churned"]
        )

    customer_view = inactive_high_balance.copy()

    if geography != "All":
        customer_view = customer_view[
            customer_view["Geography"] == geography
        ]

    if churn_status == "Retained":
        customer_view = customer_view[
            customer_view["Exited"] == 0
        ]

    elif churn_status == "Churned":
        customer_view = customer_view[
            customer_view["Exited"] == 1
        ]

    st.write(
        f"Customers matching filters: {len(customer_view):,}"
    )

    display_columns = [
        "CustomerId",
        "Geography",
        "Age",
        "Balance",
        "NumOfProducts",
        "IsActiveMember",
        "Exited"
    ]

    customer_table = customer_view[display_columns].copy()

    customer_table = customer_table.rename(
        columns={
            "CustomerId": "Customer ID",
            "Geography": "Geography",
            "Age": "Age",
            "Balance": "Account Balance",
            "NumOfProducts": "Number of Products",
            "IsActiveMember": "Active Member Status",
            "Exited": "Churn Status"
        }
    )

    customer_table["Active Member Status"] = "Inactive"

    customer_table["Churn Status"] = (
        customer_table["Churn Status"]
        .map({0: "Retained", 1: "Churned"})
    )

    st.dataframe(
        customer_table,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "These customers are inactive and have balances at or above "
        "the selected threshold. They are potential retention priorities, "
        "not automatically churned customers."
    )

# =====================================================
# MODULE 4: RETENTION STRENGTH ANALYSIS
# =====================================================

elif page == "Retention Strength Analysis":

    st.header("4. Retention Strength Analysis")

    st.write(
        "Examine the Retention Strength Index (RSI) "
        "calculated during the completed analysis."
    )

    st.caption(
        "RSI is a custom heuristic score developed for this project. "
        "It is not a standard industry metric."
    )

    overall_rsi = 46.21
    retained_rsi = 48.72
    churned_rsi = 36.40

    col1, col2, col3 = st.columns(3)

    col1.metric("Overall RSI", f"{overall_rsi:.2f}")
    col2.metric("Retained Customers RSI", f"{retained_rsi:.2f}")
    col3.metric("Churned Customers RSI", f"{churned_rsi:.2f}")

    st.divider()

    st.subheader("RSI Comparison")

    rsi_data = pd.DataFrame({
        "Customer Group": [
            "Overall",
            "Retained Customers",
            "Churned Customers"
        ],
        "RSI Score": [
            overall_rsi,
            retained_rsi,
            churned_rsi
        ]
    })

    st.bar_chart(
        rsi_data.set_index("Customer Group")
    )

    st.dataframe(
        rsi_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The retained customer group has a higher average RSI "
        "than the churned customer group in the completed analysis."
    )

    st.warning(
        "These are previously calculated aggregate scores. "
        "Customer-level RSI scores are not generated here because "
        "the original scoring formula is not available in this application."
    )

# =====================================================
# MODULE 5: CUSTOMER CHURN PREDICTION
# =====================================================

elif page == "Customer Churn Prediction":

    st.header("5. Customer Churn Prediction")

    st.write(
        "Enter customer information to estimate churn probability "
        "using the saved Random Forest model."
    )

    predictor = find_predictor(model_bundle)

    threshold = get_bundle_value(
        model_bundle,
        ["threshold", "selected_threshold", "decision_threshold"],
        0.50
    )

    if predictor is None:

        st.error(
            "Could not locate a prediction pipeline in the saved model bundle. "
            "Please check the saved model structure."
        )

    elif not hasattr(predictor, "predict_proba"):

        st.error("The saved model does not support probability prediction.")

    else:

        with st.form("churn_prediction_form"):

            st.subheader("Customer Information")

            col1, col2 = st.columns(2)

            with col1:

                credit_score = st.number_input(
                    "Credit Score",
                    min_value=300,
                    max_value=900,
                    value=650
                )

                geography = st.selectbox(
                    "Geography",
                    ["France", "Germany", "Spain"]
                )

                gender = st.selectbox(
                    "Gender",
                    ["Male", "Female"]
                )

                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=100,
                    value=35
                )

                tenure = st.number_input(
                    "Tenure (Years)",
                    min_value=0,
                    max_value=10,
                    value=5
                )

            with col2:

                balance = st.number_input(
                    "Account Balance",
                    min_value=0.0,
                    value=75000.0,
                    step=1000.0
                )

                products = st.selectbox(
                    "Number of Products",
                    [1, 2, 3, 4]
                )

                credit_card = st.selectbox(
                    "Has Credit Card?",
                    ["Yes", "No"]
                )

                active_member = st.selectbox(
                    "Is Active Member?",
                    ["Yes", "No"]
                )

                salary = st.number_input(
                    "Estimated Salary",
                    min_value=0.0,
                    value=100000.0,
                    step=1000.0
                )

            submitted = st.form_submit_button(
                "Predict Customer Churn",
                use_container_width=True
            )

        if submitted:

            input_data = pd.DataFrame(
                [[
                    credit_score,
                    geography,
                    gender,
                    age,
                    tenure,
                    balance,
                    products,
                    1 if credit_card == "Yes" else 0,
                    1 if active_member == "Yes" else 0,
                    salary
                ]],
                columns=FEATURE_COLUMNS
            )

            try:

                probability = float(
                    predictor.predict_proba(input_data)[0][1]
                )

                prediction = (
                    1 if probability >= float(threshold) else 0
                )

                st.divider()
                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

                col2.metric(
                    "Model Decision Threshold",
                    f"{float(threshold) * 100:.0f}%"
                )

                st.progress(
                    max(0.0, min(1.0, probability))
                )

                if prediction == 1:

                    st.error(
                        "Prediction: Customer is likely to churn."
                    )

                else:

                    st.success(
                        "Prediction: Customer is likely to be retained."
                    )

                st.caption(
                    "This is a machine learning estimate, not a guarantee "
                    "of future customer behavior."
                )

            except Exception as error:

                st.error(
                    f"Prediction could not be completed: {error}"
                )

# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.caption(
    "Customer Engagement & Product Utilization Analytics | "
    "Final Year Engineering Project"
)
