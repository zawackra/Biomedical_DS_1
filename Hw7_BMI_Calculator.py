import streamlit as st

st.title("BMI Calculator")

height_str = st.text_input("Input your Height:", " ")
height_unit = st.selectbox("Choose height unit:", ["Meters", "Feet"])

weight_str = st.text_input("Input your Weight:", " ")
weight_unit = st.selectbox("Choose weight unit:", ["Kilograms", "Pounds"])


height = float(height_str)
weight = float(weight_str)

if height_unit == "Feet":
    height_meters = height * 0.3048
else:
    height_meters = height
    
if weight_unit == "Pounds":
    weight_kg = weight * 0.453592
else:
    weight_kg = weight
    

bmi = weight_kg / (height_meters ** 2)

st.subheader(f"Your BMI is: **{bmi:.2f}**")