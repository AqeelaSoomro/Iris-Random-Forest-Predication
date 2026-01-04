import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("random_forest_iris_model.joblib")

# Class labels
class_names = ["Setosa", "Versicolor", "Virginica"]

# App title
st.set_page_config(page_title="Iris Flower Prediction App")
st.title("🌸 Iris Flower Prediction App")
st.write("Enter the flower measurements to predict the Iris species.")

# Sidebar inputs
st.sidebar.header("Input Features")

sepal_length = st.sidebar.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.8
)
sepal_width = st.sidebar.slider(
    "Sepal Width (cm)", 2.0, 4.5, 3.0
)
petal_length = st.sidebar.slider(
    "Petal Length (cm)", 1.0, 7.0, 4.0
)
petal_width = st.sidebar.slider(
    "Petal Width (cm)", 0.1, 2.5, 1.2
)

# Prepare input for prediction
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    st.subheader("Prediction Result")
    st.success(f"🌼 Predicted Iris Species: **{class_names[prediction[0]]}**")

    st.subheader("Prediction Probability")
    for i, class_name in enumerate(class_names):
        st.write(f"{class_name}: {prediction_proba[0][i]:.2f}")
