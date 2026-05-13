'''
Insurance Claim Approval System
Objective
Automatically approve or reject insurance claims.
Requirements
    Claim amount analysis
    Accident history
    Policy duration
    Fraud history check
    Approve/Reject output
    Decision tree visualization
'''
# Import Libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn import tree

import matplotlib.pyplot as plt

# Insurance Claim Dataset

np.random.seed(42)

n = 500

claim_amount = np.random.randint(5000, 500000, n)
accident_history = np.random.randint(0, 6, n)
policy_duration = np.random.randint(1, 15, n)
fraud_history = np.random.randint(0, 2, n)

# Approval Logic
approval = []

for i in range(n):
    if (
        claim_amount[i] < 250000 and
        accident_history[i] <= 2 and
        policy_duration[i] >= 3 and
        fraud_history[i] == 0
    ):
        approval.append(1)   # Approved
    else:
        approval.append(0)   # Rejected

df = pd.DataFrame({
    'Claim_Amount': claim_amount,
    'Accident_History': accident_history,
    'Policy_Duration': policy_duration,
    'Fraud_History': fraud_history,
    'Approval_Status': approval
})

df.to_csv("insurance_claims.csv", index=False)

print(df.head())

# Train Machine Learning Model

# Load dataset
df = pd.read_csv("insurance_claims.csv")

# Features and Target
X = df.drop("Approval_Status", axis=1)
y = df["Approval_Status"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Decision Tree Model
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Predict New Insurance Claim
df = pd.read_csv("insurance_claims.csv")

X = df.drop("Approval_Status", axis=1)
y = df["Approval_Status"]

# Train model
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X, y)

# New Claim Data
new_claim = [[120000, 1, 5, 0]]

prediction = model.predict(new_claim)

if prediction[0] == 1:
    print("Claim Approved")
else:
    print("Claim Rejected")

# Decision Tree Visualization
plt.figure(figsize=(18,10))

tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Rejected", "Approved"],
    filled=True
)

plt.title("Insurance Claim Approval Decision Tree")

plt.show()



