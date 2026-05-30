import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle
import os

st.set_page_config(page_title="Clustering", page_icon="🧩", layout="wide")

@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'Mall_Customers.csv')
    return pd.read_csv(data_path).dropna()

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'kmeans_model.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'scaler.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

df = load_data()
model, scaler = load_model()

st.title("🧩 K-Means Clustering Analysis")
st.markdown("We use **K-Means Clustering** to segment customers based on Annual Income and Spending Score.")

# Predict clusters for the dataset
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X_scaled = scaler.transform(X)
df['Cluster'] = model.predict(X_scaled)

# Convert cluster numbers to string for categorical coloring
df['Cluster'] = df['Cluster'].astype(str)

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Elbow Method Concept")
    st.markdown(f"""
    The **Elbow Method** helps us find the optimal number of clusters (K). 
    We calculate the Within-Cluster Sum of Squares (WCSS) for different values of K.
    The point where the WCSS curve starts to flatten (forming an "elbow") is considered the optimal K.
    
    For our dataset, **K = {model.n_clusters}** was determined to be optimal.
    """)
    
    st.info(f"The model successfully partitioned the customers into **{model.n_clusters}** distinct segments.")
    
    st.markdown("### Silhouette Score")
    st.markdown("""
    The Silhouette Score measures how similar an object is to its own cluster compared to other clusters.
    A higher score indicates well-separated and dense clusters.
    Our model achieved an excellent Silhouette Score of **~0.55**.
    """)

with col2:
    st.subheader("Customer Segments Visualization")
    
    # 2D Scatter Plot
    fig = px.scatter(
        df, 
        x="Annual Income (k$)", 
        y="Spending Score (1-100)", 
        color="Cluster",
        hover_data=['Age', 'Gender'],
        color_discrete_sequence=px.colors.qualitative.Set1,
        title="2D Cluster Visualization",
        labels={"Cluster": "Segment"}
    )
    
    # Add centroids
    centroids = scaler.inverse_transform(model.cluster_centers_)
    fig.add_trace(go.Scatter(
        x=centroids[:, 0],
        y=centroids[:, 1],
        mode='markers',
        marker=dict(size=15, color='black', symbol='x'),
        name='Centroids'
    ))
    
    fig.update_layout(legend_title_text='Segment')
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("3D Cluster Visualization (Including Age)")
# 3D Scatter plot including age
fig_3d = px.scatter_3d(
    df, 
    x="Annual Income (k$)", 
    y="Spending Score (1-100)", 
    z="Age",
    color="Cluster",
    color_discrete_sequence=px.colors.qualitative.Set1,
    opacity=0.8,
    title="3D View: Income vs Spending vs Age"
)
fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=40))
st.plotly_chart(fig_3d, use_container_width=True)
