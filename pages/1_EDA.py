import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")

@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'Mall_Customers.csv')
    return pd.read_csv(data_path).dropna()

df = load_data()

st.title("📊 Exploratory Data Analysis")
st.markdown("Understand the demographics and financial behavior of our customer base.")

# Top KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", len(df))
col2.metric("Average Age", f"{int(df['Age'].mean())} yrs")
col3.metric("Avg Annual Income", f"${int(df['Annual Income (k$)'].mean())}k")
col4.metric("Avg Spending Score", int(df['Spending Score (1-100)'].mean()))

st.divider()

# Interactive Filters
st.sidebar.header("Filter Data")
gender_filter = st.sidebar.multiselect("Select Gender", options=df['Gender'].unique(), default=df['Gender'].unique())
age_range = st.sidebar.slider("Select Age Range", int(df['Age'].min()), int(df['Age'].max()), (int(df['Age'].min()), int(df['Age'].max())))

# Apply filters
filtered_df = df[(df['Gender'].isin(gender_filter)) & (df['Age'] >= age_range[0]) & (df['Age'] <= age_range[1])]

st.subheader("Data Overview")
st.dataframe(filtered_df.head(10), use_container_width=True)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Gender Distribution")
    fig = px.pie(filtered_df, names='Gender', hole=0.4, color_discrete_sequence=['#4F46E5', '#EC4899'])
    fig.update_layout(margin=dict(t=0, b=0, l=0, r=0))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Age Distribution")
    fig = px.histogram(filtered_df, x='Age', nbins=15, color='Gender', color_discrete_sequence=['#4F46E5', '#EC4899'], marginal="box")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

col3, col4 = st.columns(2)

with col3:
    st.subheader("Annual Income Distribution")
    fig = px.histogram(filtered_df, x='Annual Income (k$)', nbins=15, color_discrete_sequence=['#10B981'], marginal="violin")
    st.plotly_chart(fig, use_container_width=True)

with col4:
    st.subheader("Spending Score Distribution")
    fig = px.histogram(filtered_df, x='Spending Score (1-100)', nbins=15, color_discrete_sequence=['#F59E0B'], marginal="violin")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Relationship: Income vs Spending Score")
fig = px.scatter(
    filtered_df, 
    x="Annual Income (k$)", 
    y="Spending Score (1-100)", 
    color="Gender",
    size="Age",
    hover_data=['CustomerID'],
    color_discrete_sequence=['#4F46E5', '#EC4899'],
    title="Income vs Spending Bubble Chart (Size = Age)"
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Feature Correlation")
# Compute correlation matrix for numeric columns only
corr_matrix = filtered_df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].corr()

fig = px.imshow(
    corr_matrix, 
    text_auto=True, 
    aspect="auto", 
    color_continuous_scale='Blues',
    title="Correlation Heatmap"
)
st.plotly_chart(fig, use_container_width=True)
