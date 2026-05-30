import pandas as pd
import numpy as np
import os

def generate_mall_customers():
    np.random.seed(42)
    
    n_customers = 200
    
    customer_ids = np.arange(1, n_customers + 1)
    genders = np.random.choice(['Male', 'Female'], size=n_customers, p=[0.44, 0.56]) # Real dataset has roughly 56% Female
    
    # We will generate clusters to mimic the real dataset structure
    # Real dataset has 5 distinct clusters for Annual Income vs Spending Score
    # 1: Low Income, Low Spending
    # 2: Low Income, High Spending
    # 3: Medium Income, Medium Spending
    # 4: High Income, Low Spending
    # 5: High Income, High Spending
    
    ages = []
    incomes = []
    spending_scores = []
    
    for i in range(n_customers):
        if i < 22:
            # Low Income, Low Spending
            ages.append(np.random.randint(30, 68))
            incomes.append(np.random.randint(15, 40))
            spending_scores.append(np.random.randint(3, 40))
        elif i < 44:
            # Low Income, High Spending
            ages.append(np.random.randint(18, 36))
            incomes.append(np.random.randint(15, 40))
            spending_scores.append(np.random.randint(60, 100))
        elif i < 125:
            # Medium Income, Medium Spending
            ages.append(np.random.randint(18, 71))
            incomes.append(np.random.randint(40, 70))
            spending_scores.append(np.random.randint(40, 60))
        elif i < 160:
            # High Income, Low Spending
            ages.append(np.random.randint(19, 60))
            incomes.append(np.random.randint(70, 138))
            spending_scores.append(np.random.randint(1, 40))
        else:
            # High Income, High Spending
            ages.append(np.random.randint(27, 41))
            incomes.append(np.random.randint(70, 138))
            spending_scores.append(np.random.randint(60, 100))
            
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Gender': genders,
        'Age': ages,
        'Annual Income (k$)': incomes,
        'Spending Score (1-100)': spending_scores
    })
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df['CustomerID'] = np.arange(1, n_customers + 1)
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    
    # Save to CSV
    csv_path = os.path.join(os.path.dirname(__file__), 'Mall_Customers.csv')
    df.to_csv(csv_path, index=False)
    print(f"Dataset generated and saved to {csv_path}")

if __name__ == '__main__':
    generate_mall_customers()
