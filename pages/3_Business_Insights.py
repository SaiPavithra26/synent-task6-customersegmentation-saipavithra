import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
import os

st.set_page_config(page_title="Business Insights", page_icon="💡", layout="wide")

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

# Predict
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X_scaled = scaler.transform(X)
df['Cluster'] = model.predict(X_scaled)

st.title("💡 Business Insights & Strategies")
st.markdown("Actionable marketing strategies based on customer segments.")

# Analyze clusters to name them automatically based on their centers
centroids = scaler.inverse_transform(model.cluster_centers_)
cluster_names = {}

for i, center in enumerate(centroids):
    income = center[0]
    spending = center[1]
    
    if income > 70 and spending > 70:
        name = "🌟 VIP / Premium Customers"
        desc = "High Income, High Spending. These are your most valuable customers."
        strategy = "Offer exclusive premium memberships, early access to new products, and personalized luxury services."
    elif income > 70 and spending < 40:
        name = "🛡️ Careful Savers"
        desc = "High Income, Low Spending. They have purchasing power but are hesitant to spend."
        strategy = "Target them with high-value propositions, warranties, and quality-focused marketing rather than discounts."
    elif income < 40 and spending > 70:
        name = "🔥 Careless Spenders"
        desc = "Low Income, High Spending. They spend highly relative to their income."
        strategy = "Provide installment plans (Buy Now Pay Later), flash sales, and loyalty points to retain them without causing financial strain."
    elif income < 40 and spending < 40:
        name = "📉 Budget Conscious"
        desc = "Low Income, Low Spending. These customers are highly price-sensitive."
        strategy = "Focus on discounts, clearance sales, and budget-friendly product bundles to encourage purchases."
    else:
        name = "👥 Standard / Average Customers"
        desc = "Medium Income, Medium Spending. The reliable, everyday shopper."
        strategy = "Keep them engaged with regular promotions, email newsletters, and broad-appeal marketing campaigns."
        
    cluster_names[i] = {"name": name, "desc": desc, "strategy": strategy}

# Display Insights
for i in range(model.n_clusters):
    st.markdown(f"### Segment {i}: {cluster_names[i]['name']}")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        cluster_data = df[df['Cluster'] == i]
        st.metric("Total Customers in Segment", len(cluster_data))
        st.metric("Avg Annual Income", f"${int(cluster_data['Annual Income (k$)'].mean())}k")
        st.metric("Avg Spending Score", f"{int(cluster_data['Spending Score (1-100)'].mean())}")
    
    with col2:
        st.info(f"**Profile:** {cluster_names[i]['desc']}")
        st.success(f"**Marketing Strategy:** {cluster_names[i]['strategy']}")
        
        # Gender breakdown in this cluster
        fig = px.pie(cluster_data, names='Gender', hole=0.5, title=f"Gender Distribution in {cluster_names[i]['name']}")
        fig.update_layout(height=250, margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)
    
    st.divider()

st.subheader("Dataset Download")
st.markdown("Download the fully segmented dataset for your CRM or marketing automation tools.")

# Prepare download
csv = df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Download Segmented Customer Data as CSV",
    data=csv,
    file_name='segmented_mall_customers.csv',
    mime='text/csv',
)
