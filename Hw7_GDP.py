import streamlit as st
import pandas as pd
import requests as rq
from io import StringIO
import plotly.express as px

st.title("GDP by Region")

url = "https://en.wikipedia.org/wiki/List_of_countries_by_GDP_(nominal)"
page = rq.get(url, headers={"User-Agent": "Mozilla/5.0"})
df = pd.read_html(StringIO(page.text), match="IMF")[0]

df.columns = ["Country", "IMF", "World Bank", "United Nations"] + list(df.columns[4:])

df["Country"] = df["Country"].astype(str).str.replace(r"\[.*?\]", "", regex=True).str.strip()
for col in ["IMF", "World Bank", "United Nations"]:
    df[col] = pd.to_numeric(df[col].astype(str).str.replace(r"[^\d.]", "", regex=True), errors="coerce")

region_url = "https://en.wikipedia.org/w/index.php?title=List_of_countries_by_GDP_(nominal)&oldid=1187446467"
region_page = rq.get(region_url, headers={"User-Agent": "Mozilla/5.0"})
region_df = pd.read_html(StringIO(region_page.text), match="Country/Territory")[0]
region_map = dict(zip(region_df.iloc[:, 0].astype(str).str.strip(), region_df.iloc[:, 1].astype(str).str.strip()))

df["Region"] = df["Country"].map(region_map)
df = df.dropna(subset=["Region"])
df = df[~df["Country"].str.contains("World|Total|Gross regional product", case=False, na=False)]

source = st.selectbox("Choose Source:", ["IMF", "World Bank", "United Nations"])
plot_df = df.dropna(subset=[source])
fig = px.bar(plot_df, x="Region", y=source, color="Country", barmode="stack")
st.plotly_chart(fig)