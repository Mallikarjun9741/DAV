# Workforce Retention & Burnout Risk Exploration

## 1. Project Overview

The Workforce Retention & Burnout Risk Exploration project uses Data Analytics and Machine Learning to study employee attrition and workplace factors that may be associated with employee burnout risk.

The project analyses employee information such as age, monthly income, job satisfaction, work-life balance, overtime, job role, and years at the company.

Machine Learning classification algorithms are used to predict employee attrition and help identify patterns associated with employees leaving an organization.

## 2. Objectives

- Analyse employee data and workforce patterns.
- Understand employee attrition across departments and job roles.
- Explore workplace factors associated with potential burnout risk.
- Apply Machine Learning algorithms to predict employee attrition.
- Compare different classification models.
- Build an interactive dashboard using Streamlit.
- Present useful insights to support HR decision-making.

## 3. Dataset

**Dataset:** IBM HR Analytics Employee Attrition & Performance

**Dataset size:** 1,470 employee records and 35 attributes.

**Target variable:** Attrition

- Yes – Employee left the organization.
- No – Employee stayed in the organization.

The dataset contains employee demographics, job details, income, satisfaction levels, and work-related information.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Joblib

## 5. Machine Learning Algorithms

The following classification algorithms are implemented and compared:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

The best-performing model is selected based on the F1-score.

## 6. Data Preprocessing

The project applies the following preprocessing techniques:

- Handling missing values using imputation.
- Standardization of numerical features.
- One-Hot Encoding of categorical features.
- Splitting the dataset into training and testing sets.
- Applying Principal Component Analysis (PCA) during exploratory analysis, where applicable.

## 7. Dashboard Features

The Streamlit dashboard contains the following sections:

1. **HR Overview:** Displays employee statistics and key performance indicators.
2. **Employee Analysis:** Explores employee demographics and job-related information.
3. **Employee Attrition:** Analyses employee attrition patterns.
4. **Burnout Risk Analysis:** Explores workplace factors associated with potential burnout risk.
5. **Machine Learning Insights:** Compares model performance.
6. **Prediction Center:** Predicts employee attrition using employee-related inputs.
7. **HR Recommendations:** Presents data-driven suggestions for workforce management.

**Note:** The dataset does not contain a direct burnout label. Burnout risk analysis is exploratory and should not be interpreted as a validated burnout prediction or diagnosis.

## 8. Project Structure

```text
Workforce/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── models/
│   ├── attrition_model.pkl
│   └── model_results.csv
│
├── assets/
│
├── venv/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd Workforce
```

### Step 3: Create a virtual environment

```bash
py -m venv venv
```

### Step 4: Activate the virtual environment (Windows PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
py -m pip install -r requirements.txt
```

### Step 6: Train the Machine Learning models

```bash
py train_model.py
```

### Step 7: Run the Streamlit dashboard

```bash
py -m streamlit run app.py
```

The dashboard will open in your web browser.

## 10. Expected Outcome

The project provides an interactive platform for analysing employee attrition, exploring workplace trends, comparing Machine Learning models, and estimating employee attrition using a trained classification model.

It aims to support better understanding of workforce patterns and informed HR decision-making.

## 11. Future Enhancements

- Add more advanced Machine Learning models.
- Improve model performance through hyperparameter tuning.
- Include additional workforce datasets.
- Add explainable AI techniques.
- Improve dashboard reporting and visualization.
- Explore validated burnout-related datasets for future burnout modelling.

## 12. Author

**Mallikarjun Bagewadi**

B.E. Computer Science and Engineering  
National Institute of Engineering, Mysuru