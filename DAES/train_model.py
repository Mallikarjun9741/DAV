
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------

DATA_PATH = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)

# ------------------------------------------
# 2. SELECT FEATURES
# ------------------------------------------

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

features = numeric_features + categorical_features

X = df[features].copy()
y = df["Attrition"].map({"No": 0, "Yes": 1})

if y.isna().any():
    raise ValueError("Unexpected values found in Attrition column.")

# ------------------------------------------
# 3. DATA PREPROCESSING
# ------------------------------------------

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ------------------------------------------
# 4. SPLIT DATA
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ------------------------------------------
# 5. DEFINE ML MODELS
# ------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),

    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = []
trained_models = {}

# ------------------------------------------
# 6. TRAIN AND EVALUATE
# ------------------------------------------

for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy (%)": accuracy * 100,
        "Precision (%)": precision * 100,
        "Recall (%)": recall * 100,
        "F1 Score (%)": f1 * 100
    })

    trained_models[name] = pipeline

# ------------------------------------------
# 7. COMPARE MODELS
# ------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score (%)",
    ascending=False
).reset_index(drop=True)

print("\nMODEL COMPARISON")
print(results_df.round(2).to_string(index=False))

# ------------------------------------------
# 8. SELECT BEST MODEL
# ------------------------------------------

best_name = results_df.loc[0, "Model"]
best_model = trained_models[best_name]

print("\nBest model:", best_name)

# ------------------------------------------
# 9. SAVE MODEL AND RESULTS
# ------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": best_model,
        "model_name": best_name,
        "features": features
    },
    "models/attrition_model.pkl"
)

results_df.to_csv(
    "models/model_results.csv",
    index=False
)

print("\nModel saved successfully!")
print("Location: models/attrition_model.pkl")
