# ==================================
# STREAMLIT APP: CUSTOMER CHURN
# ==================================

import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.title("Customer Churn Prediction App")

st.write("Upload a CSV file containing customer data including the target column 'Exited'.")

# Load trained models
models = {
    "Logistic Regression": joblib.load("model/logistic_regression.pkl"),
    "Decision Tree": joblib.load("model/decision_tree.pkl"),
    "KNN": joblib.load("model/knn.pkl"),
    "Naive Bayes": joblib.load("model/naive_bayes.pkl"),
    "Random Forest": joblib.load("model/random_forest.pkl"),
    "XGBoost": joblib.load("model/xgboost.pkl")
}

# File uploader
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# Model selection
model_name = st.selectbox("Select Model", list(models.keys()))

if uploaded_file is not None:
    try:
        # Load dataset
        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset Preview")
        st.dataframe(df.head())

        # Check required column
        if "Exited" not in df.columns:
            st.error("❌ Uploaded CSV must contain 'Exited' column.")
        else:
            # Drop irrelevant columns
            df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

            # Separate features and target
            X = df.drop("Exited", axis=1)
            y = df["Exited"]

            # Encode categorical variables
            X = pd.get_dummies(X, drop_first=True)

            # Feature scaling
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # Select correct input
            if model_name in ["Logistic Regression", "KNN", "Naive Bayes"]:
                X_input = X_scaled
            else:
                X_input = X

            # Load model
            model = models[model_name]

            # Predictions
            y_pred = model.predict(X_input)

            # Display metrics
            st.subheader("Evaluation Metrics")
            st.write("Accuracy:", accuracy_score(y, y_pred))
            st.write("Precision:", precision_score(y, y_pred))
            st.write("Recall:", recall_score(y, y_pred))
            st.write("F1 Score:", f1_score(y, y_pred))

            # Confusion Matrix
            st.subheader("Confusion Matrix")
            st.write(confusion_matrix(y, y_pred))

    except Exception as e:
        st.error(f"⚠️ Error occurred: {e}")
