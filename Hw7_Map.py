import streamlit as st
import pandas as pd

st.title("Coordinate Finder!")

st.write("Enter the latitude and longitude to display a location")

lat = st.number_input("Latitude", value=42.3601, format="%.6f")
lon = st.number_input("Longitude", value=-71.0589, format="%.6f")

map_data = pd.DataFrame({
    "lat": [lat],
    "lon": [lon]
})

st.map(map_data)