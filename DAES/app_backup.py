
import streamlit as st
import pandas as pd
import plotly.express as px

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Workforce Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0e1726;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #19283d;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #30445f;
}
h1, h2, h3 {
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_data():
    return pd.read_csv(
        "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found. Please place the IBM HR CSV file inside the data folder.")
    st.stop()

# ---------------- SIDEBAR ----------------

st.sidebar.title("Workforce Analytics")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["HR Overview"]
)

st.sidebar.markdown("---")
st.sidebar.caption("IBM HR Analytics Dataset")

# ---------------- DASHBOARD TITLE ----------------

st.title("📊 Workforce Retention & Burnout Risk Exploration")
st.markdown("### HR Overview")
st.write("A data-driven overview of employee workforce and attrition.")

# ---------------- FILTERS ----------------

st.sidebar.subheader("Filters")

departments = ["All"] + sorted(df["Department"].dropna().unique().tolist())

selected_department = st.sidebar.selectbox(
    "Select Department",
    departments
)

filtered_df = df.copy()

if selected_department != "All":
    filtered_df = filtered_df[
        filtered_df["Department"] == selected_department
    ]

# ---------------- KPI CALCULATIONS ----------------

total_employees = len(filtered_df)

employees_left = (
    filtered_df["Attrition"] == "Yes"
).sum()

active_employees = total_employees - employees_left

attrition_rate = (
    employees_left / total_employees * 100
    if total_employees > 0 else 0
)

# ---------------- KPI CARDS ----------------

st.markdown("### Workforce Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Employees", f"{total_employees:,}")
col2.metric("Active Employees", f"{active_employees:,}")
col3.metric("Employees Left", f"{employees_left:,}")
col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

st.markdown("---")

# ---------------- CHARTS ----------------

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Employees by Department")

    dept_data = (
        filtered_df["Department"]
        .value_counts()
        .reset_index()
    )

    dept_data.columns = ["Department", "Employees"]

    fig1 = px.bar(
        dept_data,
        x="Department",
        y="Employees",
        color="Department",
        title="Department-wise Employee Distribution",
        template="plotly_dark"
    )

    st.plotly_chart(fig1, use_container_width=True)

with right_col:
    st.subheader("Employee Attrition Distribution")

    attrition_data = (
        filtered_df["Attrition"]
        .value_counts()
        .reset_index()
    )

    attrition_data.columns = ["Attrition", "Employees"]

    fig2 = px.pie(
        attrition_data,
        names="Attrition",
        values="Employees",
        hole=0.5,
        title="Employees Staying vs Leaving",
        template="plotly_dark"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ---------------- DATA PREVIEW ----------------

st.markdown("---")
st.subheader("Employee Dataset Preview")

st.dataframe(
    filtered_df.head(10),
    use_container_width=True
)

st.caption(
    "Data Source: IBM HR Analytics Employee Attrition & Performance Dataset"
)
