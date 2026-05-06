# ===============================
# SUPPLY CHAIN DASHBOARD (FINAL PRO VERSION)
# ===============================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

# -------------------------------
# PAGE CONFIG + DARK THEME
# -------------------------------
st.set_page_config(layout="wide")

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
    }
    .metric-box {
        background: linear-gradient(135deg, #1f2937, #111827);
        padding: 15px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 0 10px rgba(0,0,0,0.5);
    }
    .metric-title {
        color: #9ca3af;
        font-size: 14px;
    }
    .metric-value {
        color: #22c55e;
        font-size: 28px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# PATH SETUP
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "../data/train.csv")
FEATURES_PATH = os.path.join(BASE_DIR, "../data/features.csv")
STORES_PATH = os.path.join(BASE_DIR, "../data/stores.csv")
MODEL_PATH = os.path.join(BASE_DIR, "../models/final_model.pkl")

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    features = pd.read_csv(FEATURES_PATH)
    stores = pd.read_csv(STORES_PATH)

    df = df.merge(features, on=['Store', 'Date'], how='left')
    df = df.merge(stores, on='Store', how='left')

    df['Date'] = pd.to_datetime(df['Date'])
    df.fillna(0, inplace=True)

    return df

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("🔎 Filters")

store = st.sidebar.selectbox("Select Store", sorted(df['Store'].unique()))
dept = st.sidebar.selectbox("Select Department", sorted(df['Dept'].unique()))

df_filtered = df[(df['Store'] == store) & (df['Dept'] == dept)].copy()
df_filtered = df_filtered.sort_values('Date')

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
df_filtered['year'] = df_filtered['Date'].dt.year
df_filtered['month'] = df_filtered['Date'].dt.month
df_filtered['week'] = df_filtered['Date'].dt.isocalendar().week.astype(int)

df_filtered['lag_1'] = df_filtered['Weekly_Sales'].shift(1)
df_filtered['lag_4'] = df_filtered['Weekly_Sales'].shift(4)
df_filtered['lag_12'] = df_filtered['Weekly_Sales'].shift(12)

df_filtered['rolling_mean_4'] = df_filtered['Weekly_Sales'].rolling(4).mean()

df_filtered.fillna(0, inplace=True)

# -------------------------------
# MODEL FEATURES (IMPORTANT)
# -------------------------------
features = [
    'Store','Dept','IsHoliday','Temperature','Fuel_Price',
    'lag_1','lag_4','lag_12','rolling_mean_4',
    'year','month','week'
]

for col in features:
    if col not in df_filtered.columns:
        df_filtered[col] = 0

X = df_filtered[features].fillna(0)

# -------------------------------
# PREDICTION
# -------------------------------
df_filtered['Prediction'] = model.predict(X)

# -------------------------------
# KPI SECTION
# -------------------------------
st.title("📦 Supply Chain Analytics Dashboard")

def metric_card(title, value):
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    metric_card("Avg Sales", int(df_filtered['Weekly_Sales'].mean()))
with col2:
    metric_card("Max Sales", int(df_filtered['Weekly_Sales'].max()))
with col3:
    metric_card("Min Sales", int(df_filtered['Weekly_Sales'].min()))
with col4:
    metric_card("Total Sales", int(df_filtered['Weekly_Sales'].sum()))

# -------------------------------
# ANOMALY DETECTION
# -------------------------------
df_filtered['diff'] = abs(df_filtered['Weekly_Sales'] - df_filtered['rolling_mean_4'])
threshold = df_filtered['diff'].mean() * 2
df_filtered['anomaly'] = (df_filtered['diff'] > threshold).astype(int)

# -------------------------------
# PLOT
# -------------------------------
fig = px.line(df_filtered, x='Date', y='Weekly_Sales', title='Sales Trend')

fig.update_layout(
    plot_bgcolor='#0e1117',
    paper_bgcolor='#0e1117',
    font_color='white'
)

# Prediction line
fig.add_scatter(
    x=df_filtered['Date'],
    y=df_filtered['Prediction'],
    mode='lines',
    name='Prediction',
    line=dict(color='cyan')
)

# Anomaly points
anomalies = df_filtered[df_filtered['anomaly'] == 1]

fig.add_scatter(
    x=anomalies['Date'],
    y=anomalies['Weekly_Sales'],
    mode='markers',
    name='Anomaly',
    marker=dict(color='red', size=8)
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# RAW DATA
# -------------------------------
st.subheader("📄 Raw Data")
st.dataframe(df_filtered.tail(20))