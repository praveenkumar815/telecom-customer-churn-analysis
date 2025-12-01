import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ==========================================
# STEP 1: DATA GENERATION (Simulating SQL Extraction)
# ==========================================
# We create 1000 rows of realistic Telecom data
np.random.seed(42)
n_samples = 1000

data = {
    'CustomerID': range(1001, 2001),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'Tenure': np.random.randint(1, 72, n_samples),
    'InternetService': np.random.choice(['Fiber Optic', 'DSL', 'No'], n_samples),
    'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.3, 0.2]),
    'MonthlyCharges': np.random.uniform(30, 120, n_samples).round(2),
    'Churn': np.random.choice([0, 1], n_samples, p=[0.74, 0.26]) # Industry standard churn rate
}

df = pd.DataFrame(data)
print("Data Generated Successfully...")

# ==========================================
# STEP 2: PANDAS ANALYSIS (Resume Claim)
# ==========================================
# "Identifying key churn indicators"
print("\n--- Key Insights ---")
churn_rate = df['Churn'].mean() * 100
print(f"Overall Churn Rate: {churn_rate:.2f}%")

avg_tenure_churned = df[df['Churn']==1]['Tenure'].mean()
print(f"Avg Tenure of Churned Customers: {avg_tenure_churned:.1f} months")

# ==========================================
# STEP 3: PREDICTIVE MODELING (Resume Claim)
# ==========================================
# Prepare data for Machine Learning
# Convert text columns to numbers (One-Hot Encoding)
df_model = pd.get_dummies(df, columns=['Gender', 'InternetService', 'Contract'], drop_first=True)

X = df_model.drop(['CustomerID', 'Churn'], axis=1)
y = df_model['Churn']

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train the Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\nPredictive Model Trained Successfully.")

# ==========================================
# STEP 4: EXPORT FOR POWER BI
# ==========================================
# We add the model's predictions back to the original data so we can visualize "Risk"
df['Churn_Prob'] = model.predict_proba(df_model.drop(['CustomerID', 'Churn'], axis=1))[:, 1]
df['Risk_Level'] = df['Churn_Prob'].apply(lambda x: 'High Risk' if x > 0.6 else ('Medium Risk' if x > 0.3 else 'Low Risk'))

# Save to CSV
df.to_csv('telecom_customer_churn_data.csv', index=False)
print("\nSUCCESS: 'telecom_customer_churn_data.csv' saved. Load this into Power BI!")