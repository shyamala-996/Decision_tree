'''
Industrial Machine Failure Detection
Objective
Predict machine breakdown.
Requirements
    Sensor data collection
    Temperature analysis
    Vibration monitoring
    Failure prediction
    Maintenance alert system
'''
# =========================================================
# INDUSTRIAL MACHINE FAILURE DETECTION SYSTEM
# =========================================================

# Install Required Libraries
# pip install pandas numpy scikit-learn matplotlib seaborn

# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn import tree

import matplotlib.pyplot as plt

# =========================================================
# SENSOR DATA COLLECTION (DATASET CREATION)
# =========================================================

np.random.seed(42)

n = 1000

# Generate Sensor Data
temperature = np.random.randint(20, 120, n)          # Machine Temperature
vibration = np.random.uniform(0.1, 10.0, n)          # Vibration Level
pressure = np.random.randint(50, 300, n)             # Pressure
humidity = np.random.randint(20, 90, n)              # Humidity
running_hours = np.random.randint(100, 10000, n)     # Machine Running Hours

# Failure Logic
failure = []

for i in range(n):

    if (
        temperature[i] > 85 or
        vibration[i] > 7.0 or
        pressure[i] > 250 or
        running_hours[i] > 8000
    ):
        failure.append(1)   # Machine Failure
    else:
        failure.append(0)   # Normal Condition

# Create DataFrame
df = pd.DataFrame({
    'Temperature': temperature,
    'Vibration': vibration,
    'Pressure': pressure,
    'Humidity': humidity,
    'Running_Hours': running_hours,
    'Machine_Failure': failure
})

# Save Dataset
df.to_csv("machine_sensor_data.csv", index=False)

print("\n========== SENSOR DATA ==========\n")
print(df.head())

# =========================================================
# TEMPERATURE ANALYSIS
# =========================================================

print("\n========== TEMPERATURE ANALYSIS ==========\n")

print("Maximum Temperature :", df['Temperature'].max())
print("Minimum Temperature :", df['Temperature'].min())
print("Average Temperature :", round(df['Temperature'].mean(), 2))

# High Temperature Machines
high_temp = df[df['Temperature'] > 85]

print("\nMachines with High Temperature :", len(high_temp))

# =========================================================
# VIBRATION MONITORING
# =========================================================

print("\n========== VIBRATION MONITORING ==========\n")

print("Maximum Vibration :", round(df['Vibration'].max(), 2))
print("Minimum Vibration :", round(df['Vibration'].min(), 2))
print("Average Vibration :", round(df['Vibration'].mean(), 2))

# High Vibration Machines
high_vibration = df[df['Vibration'] > 7.0]

print("\nMachines with High Vibration :", len(high_vibration))

# =========================================================
# FEATURES AND TARGET
# =========================================================

X = df.drop("Machine_Failure", axis=1)
y = df["Machine_Failure"]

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
# FAILURE PREDICTION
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
# NEW MACHINE FAILURE PREDICTION
# =========================================================

# Example Machine Sensor Data
new_machine = pd.DataFrame({
    'Temperature': [95],
    'Vibration': [8.2],
    'Pressure': [270],
    'Humidity': [65],
    'Running_Hours': [9000]
})

prediction = model.predict(new_machine)

print("\n========== MACHINE STATUS ==========\n")

if prediction[0] == 1:
    print("WARNING: MACHINE FAILURE PREDICTED")
else:
    print("Machine Operating Normally")

# =========================================================
# MAINTENANCE ALERT SYSTEM
# =========================================================

print("\n========== MAINTENANCE ALERT SYSTEM ==========\n")

if prediction[0] == 1:

    print("MAINTENANCE ALERT GENERATED")

    print("""
    Recommended Actions:
    ---------------------
    1. Check machine temperature
    2. Inspect vibration levels
    3. Reduce machine load
    4. Perform preventive maintenance
    5. Inspect internal components
    """)

else:
    print("No Maintenance Required")

# =========================================================
# FAILURE REPORT GENERATION
# =========================================================

failure_machines = df[df['Machine_Failure'] == 1]
normal_machines = df[df['Machine_Failure'] == 0]

print("\n========== MACHINE FAILURE REPORT ==========\n")

print("Total Machines :", len(df))
print("Failure Machines :", len(failure_machines))
print("Normal Machines :", len(normal_machines))

# Save Failure Report
report = pd.DataFrame({
    'Total_Machines': [len(df)],
    'Failure_Machines': [len(failure_machines)],
    'Normal_Machines': [len(normal_machines)]
})

report.to_excel(
    "machine_failure_report.xlsx",
    index=False
)

print("\nMachine Failure Report Generated Successfully")

# =========================================================
# DECISION TREE VISUALIZATION
# =========================================================

plt.figure(figsize=(22, 10))

tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Normal", "Failure"],
    filled=True
)

plt.title("Industrial Machine Failure Detection Decision Tree")

plt.show()

# =========================================================
# SENSOR DATA VISUALIZATION
# =========================================================

# Temperature Graph
plt.figure(figsize=(10, 5))

plt.plot(df['Temperature'][:100])

plt.title("Machine Temperature Monitoring")
plt.xlabel("Machine Index")
plt.ylabel("Temperature")

plt.show()

# Vibration Graph
plt.figure(figsize=(10, 5))

plt.plot(df['Vibration'][:100])

plt.title("Machine Vibration Monitoring")
plt.xlabel("Machine Index")
plt.ylabel("Vibration")

plt.show()

# =========================================================
# END OF PROJECT
# =========================================================