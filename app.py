import streamlit as st
import pickle
import numpy as np

# Load Model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load Scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(
    page_title="Wine Classification",
    page_icon="🍷",
    layout="centered"
)

st.title("🍷 Wine Classification using KNN")
st.write("Enter the wine details below to predict the wine class.")

st.subheader("Wine Features")

alcohol = st.number_input("Alcohol", min_value=0.0, format="%.2f")
malic_acid = st.number_input("Malic Acid", min_value=0.0, format="%.2f")
ash = st.number_input("Ash", min_value=0.0, format="%.2f")
alcalinity = st.number_input("Alcalinity of Ash", min_value=0.0, format="%.2f")
magnesium = st.number_input("Magnesium", min_value=0.0)
total_phenols = st.number_input("Total Phenols", min_value=0.0, format="%.2f")
flavanoids = st.number_input("Flavanoids", min_value=0.0, format="%.2f")
nonflavanoid = st.number_input("Nonflavanoid Phenols", min_value=0.0, format="%.2f")
proanthocyanins = st.number_input("Proanthocyanins", min_value=0.0, format="%.2f")
color_intensity = st.number_input("Color Intensity", min_value=0.0, format="%.2f")
hue = st.number_input("Hue", min_value=0.0, format="%.2f")
od280 = st.number_input("OD280/OD315", min_value=0.0, format="%.2f")
proline = st.number_input("Proline", min_value=0.0)

if st.button("Predict Wine Class"):

    data = np.array([[alcohol,
                      malic_acid,
                      ash,
                      alcalinity,
                      magnesium,
                      total_phenols,
                      flavanoids,
                      nonflavanoid,
                      proanthocyanins,
                      color_intensity,
                      hue,
                      od280,
                      proline]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("🍷 Predicted Wine Class: Class 1")
    elif prediction[0] == 2:
        st.success("🍷 Predicted Wine Class: Class 2")
    else:
        st.success("🍷 Predicted Wine Class: Class 3")