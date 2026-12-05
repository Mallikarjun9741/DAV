import streamlit as st
import pandas as pd
import plotly.express as px
import os
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Workforce Insights",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0E1726;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #172438;
}

h1, h2, h3 {
    color: #60A5FA;
}

div[data-testid="stMetric"] {
    background-color: #172438;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263B59;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATASET
# ==========================================

DATA_PATH = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Check your data folder.")
    st.stop()

df = load_data()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏢 Workforce Insights")
st.sidebar.caption("IBM HR Analytics Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "HR Overview",
        "Employee Analysis",
        "Employee Attrition",
        "Burnout Risk Analysis",
        "Machine Learning Insights",
        "Prediction Center",
        "HR Recommendations",
        "How Prediction Works"
    ]
)

# ==========================================
# DEPARTMENT FILTER
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("Dashboard Filter")

departments = ["All"] + sorted(
    df["Department"].dropna().unique().tolist()
)

selected_department = st.sidebar.selectbox(
    "Select Department",
    departments
)

if selected_department == "All":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["Department"] == selected_department
    ].copy()

st.sidebar.divider()
st.sidebar.caption("IBM HR Analytics Dataset")

# ==========================================
# PAGE 1: HR OVERVIEW
# ==========================================

if page == "HR Overview":

    st.title("📊 HR Overview")

    st.write(
        "Overall workforce statistics and employee insights."
    )

    total = len(filtered_df)

    active = len(
        filtered_df[filtered_df["Attrition"] == "No"]
    )

    left = len(
        filtered_df[filtered_df["Attrition"] == "Yes"]
    )

    rate = left / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Employees", total)
    c2.metric("Active Employees", active)
    c3.metric("Employees Left", left)
    c4.metric("Attrition Rate", f"{rate:.2f}%")

    st.divider()

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Department Distribution")

        dept = (
            filtered_df["Department"]
            .value_counts()
            .reset_index()
        )

        dept.columns = ["Department", "Employees"]

        fig = px.bar(
            dept,
            x="Department",
            y="Employees",
            color="Department",
            title="Employees by Department",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Employee Attrition")

        attrition = (
            filtered_df["Attrition"]
            .value_counts()
            .reset_index()
        )

        attrition.columns = ["Attrition", "Employees"]

        fig = px.pie(
            attrition,
            names="Attrition",
            values="Employees",
            hole=0.5,
            title="Stay vs Leave",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Employee Data Preview")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True
    )

# ==========================================
# PAGE 2: EMPLOYEE ANALYSIS
# ==========================================

elif page == "Employee Analysis":

    st.title("👥 Employee Analysis")

    st.write(
        "Explore employee demographics, income and satisfaction."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Age Distribution")

        fig = px.histogram(
            filtered_df,
            x="Age",
            nbins=20,
            title="Employee Age Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Department Distribution")

        dept = (
            filtered_df["Department"]
            .value_counts()
            .reset_index()
        )

        dept.columns = ["Department", "Employees"]

        fig = px.bar(
            dept,
            x="Department",
            y="Employees",
            color="Department",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Monthly Income Analysis")

        fig = px.histogram(
            filtered_df,
            x="MonthlyIncome",
            color="Department",
            nbins=30,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Job Satisfaction")

        satisfaction = (
            filtered_df["JobSatisfaction"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        satisfaction.columns = [
            "Satisfaction Level",
            "Employees"
        ]

        fig = px.bar(
            satisfaction,
            x="Satisfaction Level",
            y="Employees",
            color="Satisfaction Level",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Employee Information")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

# ==========================================
# PAGE 3: EMPLOYEE ATTRITION
# ==========================================

elif page == "Employee Attrition":

    st.title("📉 Employee Attrition Analysis")

    st.write(
        "Analyze factors associated with employee exits."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Attrition by Department")

        fig = px.histogram(
            filtered_df,
            x="Department",
            color="Attrition",
            barmode="group",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Attrition by Overtime")

        overtime = (
            filtered_df.groupby(
                ["OverTime", "Attrition"]
            )
            .size()
            .reset_index(name="Employees")
        )

        fig = px.bar(
            overtime,
            x="OverTime",
            y="Employees",
            color="Attrition",
            barmode="group",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Attrition by Job Role")

        fig = px.histogram(
            filtered_df,
            x="JobRole",
            color="Attrition",
            barmode="group",
            template="plotly_dark"
        )

        fig.update_xaxes(tickangle=45)

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Income and Attrition")

        fig = px.box(
            filtered_df,
            x="Attrition",
            y="MonthlyIncome",
            color="Attrition",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Attrition Statistics")

    attrition_table = (
        filtered_df.groupby("Attrition")
        .agg(
            Employees=("EmployeeNumber", "count"),
            AverageAge=("Age", "mean"),
            AverageIncome=("MonthlyIncome", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        attrition_table.round(2),
        use_container_width=True
    )
    # ==========================================
# PAGE 4: BURNOUT RISK ANALYSIS
# ==========================================

elif page == "Burnout Risk Analysis":

    st.title("🔥 Burnout Risk Analysis")

    st.write(
        "Explore workplace factors that may be associated "
        "with employee stress and retention."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Overtime Distribution")

        fig = px.histogram(
            filtered_df,
            x="OverTime",
            color="OverTime",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Work-Life Balance")

        balance = (
            filtered_df["WorkLifeBalance"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        balance.columns = [
            "Balance Level",
            "Employees"
        ]

        fig = px.bar(
            balance,
            x="Balance Level",
            y="Employees",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Job Involvement")

        fig = px.histogram(
            filtered_df,
            x="JobInvolvement",
            color="Attrition",
            barmode="group",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.subheader("Environment Satisfaction")

        fig = px.histogram(
            filtered_df,
            x="EnvironmentSatisfaction",
            color="Attrition",
            barmode="group",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "These are exploratory workplace indicators, not a "
        "validated burnout diagnosis or burnout prediction."
    )


# ==========================================
# PAGE 5: MACHINE LEARNING INSIGHTS
# ==========================================

elif page == "Machine Learning Insights":

    st.title("🤖 Machine Learning Insights")

    st.write(
        "Compare the performance of trained classification models."
    )

    results_path = "models/model_results.csv"

    if os.path.exists(results_path):

        results_df = pd.read_csv(results_path)

        st.subheader("Model Performance Comparison")

        st.dataframe(
            results_df.round(2),
            use_container_width=True
        )

        fig = px.bar(
            results_df,
            x="Model",
            y="F1 Score (%)",
            color="Model",
            title="Model Comparison Based on F1 Score",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        best_name = results_df.iloc[0]["Model"]

        st.success(
            f"Best model based on F1-score: {best_name}"
        )

    else:

        st.warning(
            "Model results not found. Run py train_model.py first."
        )


# ==========================================
# PAGE 6: PREDICTION CENTER
# ==========================================

elif page == "Prediction Center":

    st.title("🔮 Employee Attrition Prediction")

    st.write(
        "Enter employee information to estimate attrition probability."
    )

    model_path = "models/attrition_model.pkl"

    if not os.path.exists(model_path):

        st.warning(
            "Trained model not found. Run py train_model.py first."
        )

        st.stop()

    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    model_name = model_bundle["model_name"]

    st.info(f"Using trained model: {model_name}")

    numeric_features = [
        "Age",
        "MonthlyIncome",
        "JobSatisfaction",
        "YearsAtCompany",
        "WorkLifeBalance",
        "JobInvolvement",
        "EnvironmentSatisfaction",
        "DistanceFromHome",
        "StockOptionLevel",
        "TotalWorkingYears"
    ]

    categorical_features = [
        "OverTime",
        "BusinessTravel",
        "Department",
        "JobRole",
        "MaritalStatus"
    ]

    employee = {}

    with st.form("prediction_form"):

        st.subheader("Employee Details")

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("#### Personal and Work Details")

            for feature in numeric_features[:5]:

                minimum = int(df[feature].min())
                maximum = int(df[feature].max())
                default = int(df[feature].median())

                employee[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=default
                )

        with c2:

            st.markdown("#### Job and Satisfaction Details")

            for feature in numeric_features[5:]:

                minimum = int(df[feature].min())
                maximum = int(df[feature].max())
                default = int(df[feature].median())

                employee[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=default
                )

        st.markdown("#### Categorical Information")

        c1, c2 = st.columns(2)

        with c1:

            for feature in categorical_features[:3]:

                options = sorted(
                    df[feature].dropna().unique().tolist()
                )

                default = df[feature].mode()[0]

                employee[feature] = st.selectbox(
                    feature,
                    options,
                    index=options.index(default)
                )

        with c2:

            for feature in categorical_features[3:]:

                options = sorted(
                    df[feature].dropna().unique().tolist()
                )

                default = df[feature].mode()[0]

                employee[feature] = st.selectbox(
                    feature,
                    options,
                    index=options.index(default)
                )

        submitted = st.form_submit_button(
            "Predict Employee Attrition",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([employee])

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        stay_probability = (
            probabilities[classes.index(0)] * 100
        )

        leave_probability = (
            probabilities[classes.index(1)] * 100
        )

        st.divider()

        st.subheader("Prediction Result")

        c1, c2 = st.columns(2)

        c1.metric(
            "Stay Probability",
            f"{stay_probability:.2f}%"
        )

        c2.metric(
            "Leave Probability",
            f"{leave_probability:.2f}%"
        )

        if prediction == 1:

            st.error(
                "Model prediction: Employee may leave."
            )

        else:

            st.success(
                "Model prediction: Employee may stay."
            )

        result_df = pd.DataFrame({
            "Outcome": ["Stay", "Leave"],
            "Probability (%)": [
                stay_probability,
                leave_probability
            ]
        })

        fig = px.bar(
            result_df,
            x="Outcome",
            y="Probability (%)",
            color="Outcome",
            range_y=[0, 100],
            title="Predicted Attrition Probability",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "The probabilities are estimates from historical data, "
            "not guarantees about an individual employee."
        )

        # ==========================================
# PAGE 7: HR RECOMMENDATIONS
# ==========================================

elif page == "HR Recommendations":

    st.title("💡 HR Recommendations")

    st.write(
        "Suggested actions based on workforce analysis."
    )

    st.subheader("1. Employee Retention")

    st.write(
        "Monitor departments and job roles with higher "
        "attrition and investigate possible reasons."
    )

    st.subheader("2. Overtime Management")

    st.write(
        "Review overtime patterns and distribute workloads "
        "appropriately."
    )

    st.subheader("3. Employee Satisfaction")

    st.write(
        "Collect feedback and improve workplace satisfaction."
    )

    st.subheader("4. Work-Life Balance")

    st.write(
        "Encourage reasonable working hours and "
        "healthy work-life balance."
    )

    st.subheader("5. Career Development")

    st.write(
        "Provide employee training, mentoring and "
        "career growth opportunities."
    )

    st.success(
        "Goal: Improve employee experience and workforce retention."
    )


# ==========================================
# PAGE 8: HOW PREDICTION WORKS
# ==========================================

elif page == "How Prediction Works":

    st.title("🧠 How Employee Attrition Prediction Works")

    st.write(
        "Understand how the Machine Learning model makes predictions."
    )

    st.divider()

    st.subheader("1. Dataset")

    st.write(
        "We use the IBM HR Analytics dataset containing employee "
        "information. The target variable is Attrition."
    )

    st.info(
        "Attrition = 0 means Stay. Attrition = 1 means Leave."
    )

    st.subheader("2. Input Features")

    st.write("The model receives 15 employee-related features.")

    with st.expander("10 Numerical Features"):
        st.write("""
        1. Age
        2. Monthly Income
        3. Job Satisfaction
        4. Years at Company
        5. Work-Life Balance
        6. Job Involvement
        7. Environment Satisfaction
        8. Distance From Home
        9. Stock Option Level
        10. Total Working Years
        """)

    with st.expander("5 Categorical Features"):
        st.write("""
        1. OverTime
        2. BusinessTravel
        3. Department
        4. JobRole
        5. MaritalStatus
        """)

    st.subheader("3. Model Training")

    st.write("""
    Four classification algorithms are compared:

    - Logistic Regression
    - Decision Tree
    - Random Forest
    - K-Nearest Neighbors (KNN)

    Their performance is evaluated using Accuracy, Precision,
    Recall and F1-score. The model with the highest F1-score
    is selected.
    """)

    model_path = "models/attrition_model.pkl"

    if os.path.exists(model_path):

        try:
            info_bundle = joblib.load(model_path)

            st.success(
                f"Currently selected model: {info_bundle['model_name']}"
            )

        except Exception:
            st.warning("Could not read the saved model information.")

    else:

        st.warning(
            "Trained model not found. Run py train_model.py first."
        )

    results_path = "models/model_results.csv"

    if os.path.exists(results_path):

        st.subheader("Model Performance Comparison")

        results_df = pd.read_csv(results_path)

        st.dataframe(
            results_df,
            use_container_width=True
        )

    st.subheader("4. How Prediction Happens")

    st.write("""
    When the user enters employee information:

    1. The details are collected.
    2. The details are converted into a DataFrame.
    3. The trained model processes the information.
    4. The model predicts Stay or Leave.
    5. The dashboard displays the estimated probabilities.
    """)

    st.code("""
input_data = pd.DataFrame([employee])

prediction = model.predict(input_data)[0]

probabilities = model.predict_proba(input_data)[0]
""", language="python")

    st.subheader("5. Understanding the Python Code")

    st.markdown("""
    - `pd.DataFrame([employee])`: Converts employee details into a table.
    - `model.predict(input_data)`: Predicts whether the employee may stay or leave.
    - `model.predict_proba(input_data)`: Calculates estimated probabilities for both outcomes.
    """)

    st.subheader("6. Complete Prediction Flow")

    st.success(
        "Employee Details → DataFrame → Trained Model → "
        "Prediction → Probability → Dashboard Result"
    )

    st.warning(
        "This model predicts employee attrition, not burnout. "
        "Its predictions are estimates based on historical data, "
        "not guarantees."
    )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Workforce Insights | IBM HR Analytics"
)