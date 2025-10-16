# app.py
import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_iris

# Load pipeline (scaler + model together)
model = joblib.load("iris_best_model.pkl")

# Load iris dataset for names
iris = load_iris()
target_names = iris.target_names

st.title("🌸 Iris Flower Classifier")
st.write("Enter flower measurements:")

# User inputs
sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0)
sepal_width = st.slider("Sepal width (cm)", 2.0, 5.0)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0)
petal_width = st.slider("Petal width (cm)", 0.1, 3.0)

if st.button("Predict"):
    # ✅ Define inputs properly
    inputs = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # If your model requires scaling, make sure it’s a pipeline with a scaler
    pred = model.predict(inputs)
    prob = model.predict_proba(inputs)

    st.success(f"🌺 Predicted Species: {target_names[pred[0]]}")
    st.write("🔍 Prediction Confidence:", np.round(prob, 3))
