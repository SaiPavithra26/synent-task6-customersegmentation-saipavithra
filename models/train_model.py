import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pickle
import os

def train_and_save_model():
    print("Loading data...")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'Mall_Customers.csv')
    df = pd.read_csv(data_path)
    
    # Handle missing values
    df = df.dropna()
    
    # Feature Selection: We will use Annual Income and Spending Score for clustering
    # to maintain the 2D cluster visual interpretability.
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    
    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Determining optimal clusters using Silhouette Score...")
    best_score = -1
    best_k = 5 # Default to 5 based on Mall Customer standard dataset
    
    for k in range(3, 10):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        if score > best_score:
            best_score = score
            best_k = k
            
    print(f"Optimal number of clusters: {best_k} with Silhouette Score: {best_score:.4f}")
    
    # Train final model
    print("Training final model...")
    kmeans_final = KMeans(n_clusters=best_k, init='k-means++', random_state=42, n_init=10)
    kmeans_final.fit(X_scaled)
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    
    # Save the model and the scaler
    model_path = os.path.join(os.path.dirname(__file__), 'kmeans_model.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump(kmeans_final, f)
        
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
        
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")
    
    # Also save the clustered data to reports/
    df['Cluster'] = kmeans_final.labels_
    
    # Remap clusters to standard names for insights
    # Let's map them based on characteristics
    cluster_centers = scaler.inverse_transform(kmeans_final.cluster_centers_)
    
    reports_dir = os.path.join(os.path.dirname(__file__), '..', 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    
    clustered_data_path = os.path.join(reports_dir, 'clustered_customers.csv')
    df.to_csv(clustered_data_path, index=False)
    print(f"Clustered data saved to {clustered_data_path}")

if __name__ == '__main__':
    train_and_save_model()
