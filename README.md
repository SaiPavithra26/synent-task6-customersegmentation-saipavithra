# Customer Segmentation using K-Means Clustering

This is an end-to-end Data Science and Machine Learning project that groups customers based on purchasing behavior and demographics using K-Means Clustering. It features a complete pipeline from Data Preprocessing and Exploratory Data Analysis (EDA) to Model Building and a fully interactive Streamlit Dashboard.

## 🎯 Project Objective
The goal is to develop a customer segmentation system that helps businesses:
- Identify valuable customers
- Understand customer spending behavior
- Improve marketing strategies
- Create targeted promotions
- Analyze customer groups visually

## 🚀 Features
1. **Data Cleaning & Preprocessing:** Handles missing values, performs feature scaling, and structures data for ML.
2. **Exploratory Data Analysis (EDA):** Detailed demographic and financial distribution analysis with modern visualizations.
3. **Machine Learning Model:** Implements the Elbow Method and Silhouette Score to find the optimal number of clusters, followed by K-Means clustering.
4. **Interactive Dashboard:** Built with Streamlit, providing dataset upload, dynamic charts, cluster visualization, and KPI metrics.
5. **Business Insights:** Interprets cluster profiles (e.g., Premium vs. Budget-conscious customers) to provide actionable marketing recommendations.

## 🗂️ Project Structure
```text
customer-segmentation-project/
│
├── data/                  # Contains the Mall Customers dataset and generating scripts
├── notebooks/             # Jupyter notebook with detailed EDA and clustering experiments
├── app/                   # Streamlit dashboard application files
│   ├── main.py            # Dashboard entry point
│   └── pages/             # Individual pages for EDA, Clustering, and Insights
├── models/                # Trained model scripts and serialized models (.pkl)
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## 📊 Dataset
This project uses the **Mall Customer Segmentation Dataset**.
Features include:
- `CustomerID`: Unique ID assigned to the customer
- `Gender`: Gender of the customer
- `Age`: Age of the customer
- `Annual Income (k$)`: Annual Income of the customer in thousands
- `Spending Score (1-100)`: Score assigned by the mall based on customer behavior and spending nature

## 🛠️ Technologies Used
- **Python** (Programming Language)
- **Streamlit** (Frontend Dashboard)
- **Pandas, NumPy** (Data Manipulation)
- **Scikit-learn** (Machine Learning)
- **Matplotlib, Seaborn, Plotly** (Data Visualization)

## ⚙️ Installation & Usage

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd customer-segmentation-project
   ```

2. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate the Dataset & Train the Model:**
   ```bash
   python data/get_dataset.py
   python models/train_model.py
   ```

4. **Run the Streamlit Dashboard:**
   ```bash
   streamlit run app/main.py
   ```

## 📈 Future Improvements
- Integrate DBSCAN or Hierarchical Clustering for comparison.
- Add real-time customer behavior predictions via an API.
- Deploy the Streamlit application to Streamlit Cloud or Heroku.
