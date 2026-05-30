import streamlit as st

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .stMetric {
        background-color: #E0E7FF;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #4F46E5;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🛍️ Mall Customer Segmentation Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Discover insights into customer behavior using Machine Learning</div>', unsafe_allow_html=True)

st.markdown("""
### Welcome to the Customer Analytics Platform

This dashboard leverages **K-Means Clustering** to automatically group mall customers into distinct segments based on their **Annual Income** and **Spending Score**.

#### 🚀 How to use this dashboard:
1. **EDA (Exploratory Data Analysis):** Navigate to the EDA page to understand the raw demographics and distributions of our customer base.
2. **Clustering:** View the mathematical basis of our segmentation, including optimal cluster selection and 2D/3D visualizations of customer groups.
3. **Business Insights:** Discover actionable strategies tailored to each customer segment.

#### 📊 About the Data:
- **Demographics:** Age, Gender
- **Financials:** Annual Income (k$)
- **Behavior:** Spending Score (1-100)

Use the sidebar on the left to navigate through the different sections of the analysis.
""")

st.image("https://images.unsplash.com/photo-1519567281023-ec2d7ee6ab38?q=80&w=1470&auto=format&fit=crop", caption="Data-driven retail analytics", use_column_width=True)

st.sidebar.success("Select a page above.")
