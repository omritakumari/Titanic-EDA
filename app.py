
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_title="Titanic EDA & ML Dashboard",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic EDA & Survival Prediction")
st.write("Explore Titanic passenger data and predict survival using Machine Learning.")

# Load dataset
@st.cache_data
def load_data():
    paths = [
        "data/titanic_cleaned.csv",
        "data/titanic_cleaned_final.csv"
    ]

    for path in paths:
        try:
            data = pd.read_csv(path)
            data.columns = data.columns.str.strip().str.lower()
            if "survived" in data.columns:
                return data
        except FileNotFoundError:
            continue

    raise FileNotFoundError("Titanic cleaned dataset not found.")

try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["EDA Dashboard", "ML Prediction"]
)

# EDA DASHBOARD
if page == "EDA Dashboard":

    st.header("📊 Exploratory Data Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Passengers", len(df))
    col2.metric("Survived", int(df["survived"].sum()))
    col3.metric(
        "Survival Rate",
        f"{df['survived'].mean() * 100:.2f}%"
    )

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Survival Distribution")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="survived", ax=ax)
    ax.set_xticks([0, 1], ["Not Survived", "Survived"])
    ax.set_xlabel("Passenger Outcome")
    st.pyplot(fig)
    plt.close(fig)

    if "sex" in df.columns:
        st.subheader("Survival by Gender")

        fig, ax = plt.subplots()
        sns.barplot(data=df, x="sex", y="survived", ax=ax)
        ax.set_ylabel("Survival Rate")
        st.pyplot(fig)
        plt.close(fig)

    if "pclass" in df.columns:
        st.subheader("Survival by Passenger Class")

        fig, ax = plt.subplots()
        sns.barplot(data=df, x="pclass", y="survived", ax=ax)
        ax.set_ylabel("Survival Rate")
        st.pyplot(fig)
        plt.close(fig)

    if "age" in df.columns:
        st.subheader("Age Distribution")

        fig, ax = plt.subplots()
        sns.histplot(df["age"].dropna(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Age")
        st.pyplot(fig)
        plt.close(fig)

    if "fare" in df.columns:
        st.subheader("Fare Distribution")

        fig, ax = plt.subplots()
        sns.histplot(df["fare"].dropna(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Fare")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(include=np.number)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

# MACHINE LEARNING PREDICTION
elif page == "ML Prediction":

    st.header("🤖 Titanic Survival Prediction")

    features = [
        "pclass", "sex", "age",
        "sibsp", "parch", "fare", "embarked"
    ]

    available_features = [col for col in features if col in df.columns]

    if not available_features:
        st.error("Required prediction features are missing from the dataset.")
        st.stop()

    model_data = df[available_features + ["survived"]].copy()
    model_data = model_data.dropna(subset=["survived"])

    X = model_data[available_features]
    y = model_data["survived"].astype(int)

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [
        col for col in available_features if col not in numeric_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Enter Passenger Details")

    with st.form("prediction_form"):

        inputs = {}

        col1, col2 = st.columns(2)

        for index, feature in enumerate(available_features):
            container = col1 if index % 2 == 0 else col2

            with container:
                if feature == "pclass":
                    inputs[feature] = st.selectbox(
                        "Passenger Class", [1, 2, 3]
                    )

                elif feature == "sex":
                    inputs[feature] = st.selectbox(
                        "Gender", ["male", "female"]
                    )

                elif feature == "age":
                    inputs[feature] = st.number_input(
                        "Age", min_value=0.0, max_value=100.0, value=25.0
                    )

                elif feature == "sibsp":
                    inputs[feature] = st.number_input(
                        "Siblings / Spouses", min_value=0, value=0
                    )

                elif feature == "parch":
                    inputs[feature] = st.number_input(
                        "Parents / Children", min_value=0, value=0
                    )

                elif feature == "fare":
                    inputs[feature] = st.number_input(
                        "Ticket Fare", min_value=0.0, value=30.0
                    )

                elif feature == "embarked":
                    inputs[feature] = st.selectbox(
                        "Port of Embarkation",
                        ["S", "C", "Q"]
                    )

                else:
                    if feature in numeric_features:
                        inputs[feature] = st.number_input(
                            feature.title(), value=0.0
                        )
                    else:
                        inputs[feature] = st.text_input(feature.title())

        submitted = st.form_submit_button("Predict Survival")

    if submitted:
        passenger = pd.DataFrame([inputs], columns=available_features)

        prediction = model.predict(passenger)[0]
        probability = model.predict_proba(passenger)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("🎉 Prediction: Passenger is likely to SURVIVE!")
        else:
            st.error("Prediction: Passenger is likely NOT TO SURVIVE.")

        st.write(f"Survival Probability: **{probability[1] * 100:.2f}%**")
        st.write(f"Non-Survival Probability: **{probability[0] * 100:.2f}%**")

    with st.expander("Model Evaluation"):
        st.write("Classification Report")
        st.text(classification_report(y_test, predictions))