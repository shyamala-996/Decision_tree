'''
Cyber Attack Risk Classification
Objective
Classify cyber threats.
Requirements
    Login activity monitoring
    Suspicious IP tracking
    Network traffic analysis
    Threat classification
    Security alert system
'''
# =========================================================
# CYBER ATTACK RISK CLASSIFICATION SYSTEM
# =========================================================

# Install Required Libraries
# pip install pandas numpy scikit-learn matplotlib seaborn openpyxl

# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn import tree

import matplotlib.pyplot as plt

# =========================================================
# LOGIN ACTIVITY MONITORING (DATASET CREATION)
# =========================================================

np.random.seed(42)

n = 1000

# Login Attempts
login_attempts = np.random.randint(1, 50, n)

# Suspicious IP Activity
suspicious_ip = np.random.choice(
    ['Yes', 'No'],
    n
)

# Network Traffic (MB)
network_traffic = np.random.randint(50, 5000, n)

# Failed Login Attempts
failed_logins = np.random.randint(0, 20, n)

# Unusual Access Time
unusual_access = np.random.choice(
    ['Yes', 'No'],
    n
)

# Threat Classification Logic
threat_level = []

for i in range(n):

    if (
        login_attempts[i] > 30 or
        failed_logins[i] > 10 or
        network_traffic[i] > 3500 or
        suspicious_ip[i] == 'Yes' or
        unusual_access[i] == 'Yes'
    ):
        threat_level.append("High")

    elif (
        login_attempts[i] > 15 or
        failed_logins[i] > 5
    ):
        threat_level.append("Medium")

    else:
        threat_level.append("Low")

# Create DataFrame
df = pd.DataFrame({
    'Login_Attempts': login_attempts,
    'Suspicious_IP': suspicious_ip,
    'Network_Traffic': network_traffic,
    'Failed_Logins': failed_logins,
    'Unusual_Access': unusual_access,
    'Threat_Level': threat_level
})

# Save Dataset
df.to_csv("cyber_attack_data.csv", index=False)

print("\n========== CYBER SECURITY DATA ==========\n")
print(df.head())

# =========================================================
# LOGIN ACTIVITY MONITORING
# =========================================================

print("\n========== LOGIN ACTIVITY ANALYSIS ==========\n")

print("Maximum Login Attempts :", df['Login_Attempts'].max())
print("Minimum Login Attempts :", df['Login_Attempts'].min())
print("Average Login Attempts :", round(df['Login_Attempts'].mean(), 2))

# Login Activity Graph
plt.figure(figsize=(10,5))

plt.plot(df['Login_Attempts'][:100])

plt.title("Login Activity Monitoring")
plt.xlabel("User Index")
plt.ylabel("Login Attempts")

plt.show()

# =========================================================
# SUSPICIOUS IP TRACKING
# =========================================================

print("\n========== SUSPICIOUS IP ANALYSIS ==========\n")

suspicious_count = len(df[df['Suspicious_IP'] == 'Yes'])

print("Suspicious IP Records :", suspicious_count)

# Suspicious IP Chart
ip_counts = df['Suspicious_IP'].value_counts()

plt.figure(figsize=(6,5))

ip_counts.plot(kind='bar')

plt.title("Suspicious IP Tracking")
plt.xlabel("Suspicious IP")
plt.ylabel("Count")

plt.show()

# =========================================================
# NETWORK TRAFFIC ANALYSIS
# =========================================================

print("\n========== NETWORK TRAFFIC ANALYSIS ==========\n")

print("Maximum Traffic :", df['Network_Traffic'].max())
print("Minimum Traffic :", df['Network_Traffic'].min())
print("Average Traffic :", round(df['Network_Traffic'].mean(), 2))

# Network Traffic Graph
plt.figure(figsize=(10,5))

plt.plot(df['Network_Traffic'][:100])

plt.title("Network Traffic Monitoring")
plt.xlabel("Record Index")
plt.ylabel("Traffic (MB)")

plt.show()

# =========================================================
# DATA PREPROCESSING
# =========================================================

encoder = LabelEncoder()

df['Suspicious_IP'] = encoder.fit_transform(df['Suspicious_IP'])
df['Unusual_Access'] = encoder.fit_transform(df['Unusual_Access'])
df['Threat_Level'] = encoder.fit_transform(df['Threat_Level'])

# =========================================================
# FEATURES AND TARGET
# =========================================================

X = df.drop("Threat_Level", axis=1)
y = df["Threat_Level"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# MACHINE LEARNING MODEL
# =========================================================

model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=5,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# =========================================================
# THREAT CLASSIFICATION
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# MODEL EVALUATION
# =========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL ACCURACY ==========\n")

print("Accuracy :", accuracy)

print("\n========== CLASSIFICATION REPORT ==========\n")

print(classification_report(y_test, y_pred))

# =========================================================
# NEW CYBER THREAT PREDICTION
# =========================================================

# Example User Activity
new_activity = pd.DataFrame({
    'Login_Attempts': [40],
    'Suspicious_IP': [1],
    'Network_Traffic': [4200],
    'Failed_Logins': [15],
    'Unusual_Access': [1]
})

prediction = model.predict(new_activity)

# Threat Labels
threat_labels = {
    0: "High",
    1: "Low",
    2: "Medium"
}

predicted_threat = threat_labels[prediction[0]]

print("\n========== CYBER THREAT PREDICTION ==========\n")

print("Threat Level :", predicted_threat)

# =========================================================
# SECURITY ALERT SYSTEM
# =========================================================

print("\n========== SECURITY ALERT SYSTEM ==========\n")

if predicted_threat == "High":

    print("""
    HIGH RISK ALERT
    ----------------
    1. Block suspicious IP immediately
    2. Enable multi-factor authentication
    3. Monitor live network traffic
    4. Alert cybersecurity team
    5. Perform security audit
    """)

elif predicted_threat == "Medium":

    print("""
    MEDIUM RISK ALERT
    ------------------
    1. Monitor login activities
    2. Check failed login attempts
    3. Verify user identity
    """)

else:

    print("""
    LOW RISK STATUS
    ----------------
    System operating normally
    """)

# =========================================================
# CYBER SECURITY REPORT GENERATION
# =========================================================

high_risk = len(df[df['Threat_Level'] == 0])
low_risk = len(df[df['Threat_Level'] == 1])
medium_risk = len(df[df['Threat_Level'] == 2])

report = pd.DataFrame({
    'High_Risk_Threats': [high_risk],
    'Medium_Risk_Threats': [medium_risk],
    'Low_Risk_Threats': [low_risk]
})

report.to_excel(
    "cyber_security_report.xlsx",
    index=False
)

print("\nCyber Security Report Generated Successfully")

# =========================================================
# DECISION TREE VISUALIZATION
# =========================================================

plt.figure(figsize=(22, 10))

tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=["High", "Low", "Medium"],
    filled=True
)

plt.title("Cyber Attack Risk Classification Decision Tree")

plt.show()

# =========================================================
# THREAT DISTRIBUTION VISUALIZATION
# =========================================================

plt.figure(figsize=(7,5))

threat_counts = report.T[0]

threat_counts.plot(kind='bar')

plt.title("Cyber Threat Distribution")
plt.xlabel("Threat Category")
plt.ylabel("Count")

plt.show()

# =========================================================
# END OF PROJECT
# =========================================================