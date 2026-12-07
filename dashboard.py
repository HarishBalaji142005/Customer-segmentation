from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "segmented_customers.csv"
MODEL_PATH = BASE_DIR / "customer_cluster_model.pkl"

FEATURES = [
    "Gender",
    "AnnualIncome",
    "SpendingScore",
    "LoyaltyScore",
    "PurchaseFrequency",
    "Region",
    "ProductCategory",
]
CATEGORY_COLUMNS = ["Gender", "Region", "ProductCategory"]
CONTINUOUS_COLUMNS = [
    "AnnualIncome",
    "SpendingScore",
    "LoyaltyScore",
    "PurchaseFrequency",
]

st.set_page_config(
    page_title="Customer Segmentation | Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)


@st.cache_data

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "segmented_customers.csv was not found. Put it in the same folder as dashboard.py."
        )
    data = pd.read_csv(DATA_PATH)
    required = set(FEATURES + ["Cluster"])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"The dataset is missing required columns: {', '.join(sorted(missing))}")
    data = data.dropna(subset=FEATURES + ["Cluster"]).copy()
    for col in FEATURES + ["Cluster"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=FEATURES + ["Cluster"])
    data["Cluster"] = data["Cluster"].astype(int)
    return data


@st.cache_resource

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "customer_cluster_model.pkl was not found. Run train_model.py once to create it."
        )
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
    model_bundle = load_model()
    model = model_bundle["model"]
    model_features = model_bundle["features"]
except Exception as exc:
    st.error(f"App setup error: {exc}")
    st.info("Check that the CSV, model file, and dashboard.py are in the repository root.")
    st.stop()

st.title("📊 Customer Segmentation Dashboard")
st.caption("Explore existing customer segments and estimate the cluster for a new customer.")
st.warning(
    "Data note: the supplied CSV contains standardized continuous features and encoded category codes. "
    "Prediction inputs below must use the same scale and codes. The original category-name mapping "
    "and unscaled source data were not included in the supplied project files."
)

# Sidebar filters
st.sidebar.header("Dashboard filters")

def code_options(column):
    return sorted(int(v) for v in df[column].dropna().unique())

selected_regions = st.sidebar.multiselect(
    "Region code", code_options("Region"), default=code_options("Region")
)
selected_products = st.sidebar.multiselect(
    "Product category code",
    code_options("ProductCategory"),
    default=code_options("ProductCategory"),
)
selected_genders = st.sidebar.multiselect(
    "Gender code", code_options("Gender"), default=code_options("Gender")
)

income_min, income_max = float(df["AnnualIncome"].min()), float(df["AnnualIncome"].max())
spend_min, spend_max = float(df["SpendingScore"].min()), float(df["SpendingScore"].max())
income_range = st.sidebar.slider(
    "Annual income (standardized)", income_min, income_max,
    (income_min, income_max), step=0.05
)
spending_range = st.sidebar.slider(
    "Spending score (standardized)", spend_min, spend_max,
    (spend_min, spend_max), step=0.05
)

filtered = df[
    df["Region"].isin(selected_regions)
    & df["ProductCategory"].isin(selected_products)
    & df["Gender"].isin(selected_genders)
    & df["AnnualIncome"].between(*income_range)
    & df["SpendingScore"].between(*spending_range)
].copy()

# KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers in view", f"{len(filtered):,}")
k2.metric("Clusters in view", f"{filtered['Cluster'].nunique() if not filtered.empty else 0}")
k3.metric(
    "Average income (standardized)",
    f"{filtered['AnnualIncome'].mean():.2f}" if not filtered.empty else "—",
)
k4.metric(
    "Average spending (standardized)",
    f"{filtered['SpendingScore'].mean():.2f}" if not filtered.empty else "—",
)

st.subheader("Cluster overview")
if filtered.empty:
    st.info("No customers match the selected filters. Adjust the filters in the sidebar.")
else:
    left, right = st.columns(2)
    cluster_counts = (
        filtered["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customers")
    )
    with left:
        fig = px.bar(
            cluster_counts, x="Cluster", y="Customers", color="Cluster",
            title="Number of customers in each cluster", text_auto=True
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.pie(
            cluster_counts, names="Cluster", values="Customers",
            title="Customer share by cluster", hole=0.45
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Income vs. spending")
    scatter = px.scatter(
        filtered,
        x="AnnualIncome",
        y="SpendingScore",
        color=filtered["Cluster"].astype(str),
        hover_data=["CustomerID", "Gender", "Region", "ProductCategory", "LoyaltyScore", "PurchaseFrequency"],
        labels={"color": "Cluster"},
        title="Customer distribution by cluster",
    )
    st.plotly_chart(scatter, use_container_width=True)

    st.subheader("Cluster profile")
    profile = filtered.groupby("Cluster")[CONTINUOUS_COLUMNS].mean().round(2).reset_index()
    st.dataframe(profile, use_container_width=True, hide_index=True)

    st.subheader("Filtered customer records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered customers as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customer_segments.csv",
        mime="text/csv",
    )

# New customer prediction
st.divider()
st.header("🧑‍💼 Predict a new customer's cluster")
st.write(
    "Enter the customer's values using the same encoded and standardized scale as the training dataset. "
    "The model predicts one of the cluster labels already present in your CSV."
)

with st.form("new_customer_prediction"):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender code", code_options("Gender"), help="Encoded category code from the supplied dataset.")
        region = st.selectbox("Region code", code_options("Region"), help="Encoded category code from the supplied dataset.")
        product = st.selectbox(
            "Product category code", code_options("ProductCategory"),
            help="Encoded category code from the supplied dataset."
        )
        income = st.number_input(
            "Annual income (standardized)", min_value=income_min, max_value=income_max,
            value=float(df["AnnualIncome"].median()), step=0.1,
        )
    with c2:
        spending = st.number_input(
            "Spending score (standardized)", min_value=spend_min, max_value=spend_max,
            value=float(df["SpendingScore"].median()), step=0.1,
        )
        loyalty_min, loyalty_max = float(df["LoyaltyScore"].min()), float(df["LoyaltyScore"].max())
        loyalty = st.number_input(
            "Loyalty score (standardized)", min_value=loyalty_min, max_value=loyalty_max,
            value=float(df["LoyaltyScore"].median()), step=0.1,
        )
        freq_min, freq_max = float(df["PurchaseFrequency"].min()), float(df["PurchaseFrequency"].max())
        frequency = st.number_input(
            "Purchase frequency (standardized)", min_value=freq_min, max_value=freq_max,
            value=float(df["PurchaseFrequency"].median()), step=0.1,
        )
    submitted = st.form_submit_button("Predict customer cluster", type="primary")

if submitted:
    new_customer = pd.DataFrame([{
        "Gender": gender,
        "AnnualIncome": income,
        "SpendingScore": spending,
        "LoyaltyScore": loyalty,
        "PurchaseFrequency": frequency,
        "Region": region,
        "ProductCategory": product,
    }], columns=model_features)
    predicted_cluster = int(model.predict(new_customer)[0])
    st.success(f"Predicted customer cluster: {predicted_cluster}")
    st.caption(
        "This is a model estimate based on patterns in the supplied segmented_customers.csv dataset; "
        "it is not a guarantee or a business-defined customer persona."
    )

with st.expander("About this model and dataset"):
    st.write(
        "The repository's segmented_customers.csv contains 5,000 records and 10 existing cluster labels "
        "(0–9). The prediction model is a Random Forest trained on the seven feature columns used in the "
        "project's notebook to learn those existing labels. The CustomerID and Age columns are not used "
        "for prediction."
    )
    st.write(
        "The original notebook has different clustering experiments, including a four-cluster example, "
        "while the supplied final CSV contains ten labels. This deployment follows the labels in the "
        "final CSV so the dashboard and prediction output stay consistent."
    )
