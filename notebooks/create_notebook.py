import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

text_1 = """# Customer Segmentation using K-Means Clustering
This notebook demonstrates the end-to-end Machine Learning workflow for segmenting mall customers based on their Annual Income and Spending Score.

### Steps covered:
1. Data Loading & Preprocessing
2. Exploratory Data Analysis (EDA)
3. Optimal K-Selection using the Elbow Method
4. Model Training & Silhouette Score Evaluation
5. 2D and 3D Visualization of Clusters
"""

code_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')"""

text_2 = """## 1. Data Loading and Preprocessing"""

code_2 = """# Load data
df = pd.read_csv('../data/Mall_Customers.csv')

# Handle missing values
df = df.dropna()

display(df.head())
print("\\nDataset Info:")
df.info()
print("\\nMissing Values:")
print(df.isnull().sum())"""

text_3 = """## 2. Exploratory Data Analysis (EDA)"""

code_3 = """# Gender Distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Gender', palette='Set2')
plt.title('Gender Distribution')
plt.show()

# Distribution of Age, Income, and Spending Score
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.histplot(df['Age'], kde=True, ax=axes[0], color='blue')
axes[0].set_title('Age Distribution')
sns.histplot(df['Annual Income (k$)'], kde=True, ax=axes[1], color='green')
axes[1].set_title('Annual Income Distribution')
sns.histplot(df['Spending Score (1-100)'], kde=True, ax=axes[2], color='orange')
axes[2].set_title('Spending Score Distribution')
plt.show()"""

text_4 = """## 3. K-Means Clustering: Finding Optimal K"""

code_4 = """# Feature selection and scaling
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K, wcss, 'bo-', marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS')
plt.title('The Elbow Method showing the optimal k')
plt.grid(True)
plt.show()"""

text_5 = """As seen from the plot above, the elbow occurs around **k=3** or **k=5** depending on the data."""

code_5 = """# Silhouette Score for optimal k
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
score = silhouette_score(X_scaled, labels)
print(f"Silhouette Score for k={optimal_k}: {score:.4f}")"""

text_6 = """## 4. Model Training & Visualization"""

code_6 = """# Add cluster assignments back to the dataframe
df['Cluster'] = labels

# 2D Scatter Plot using Seaborn
plt.figure(figsize=(10,7))
sns.scatterplot(
    data=df, 
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    hue='Cluster', 
    palette='Set1', 
    s=100
)

# Plot centroids
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centroids[:, 0], centroids[:, 1], c='black', s=200, marker='X', label='Centroids')
plt.title('Customer Segments')
plt.legend()
plt.show()"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text_1),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell(text_2),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell(text_3),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell(text_4),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell(text_5),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_markdown_cell(text_6),
    nbf.v4.new_code_cell(code_6)
]

os.makedirs(os.path.join(os.path.dirname(__file__)), exist_ok=True)
with open(os.path.join(os.path.dirname(__file__), 'eda_and_clustering.ipynb'), 'w') as f:
    nbf.write(nb, f)
print("Notebook created successfully!")
