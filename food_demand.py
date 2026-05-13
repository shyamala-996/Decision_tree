'''
Restaurant Food Demand Prediction
Objective
Predict food demand category.
Requirements
    Seasonal sales analysis
    Festival day analysis
    Customer traffic
    Food demand classification
    Inventory planning dashboard
'''
# =========================================================
# RESTAURANT FOOD DEMAND PREDICTION SYSTEM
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
# DATASET CREATION
# =========================================================

np.random.seed(42)

n = 1000

# Seasonal Data
season = np.random.choice(
    ['Summer', 'Winter', 'Rainy'],
    n
)

# Festival Day
festival_day = np.random.choice(
    ['Yes', 'No'],
    n
)

# Customer Traffic
customer_traffic = np.random.randint(50, 1000, n)

# Daily Sales
daily_sales = np.random.randint(5000, 100000, n)

# Weekend Indicator
weekend = np.random.choice(
    ['Yes', 'No'],
    n
)

# Food Demand Classification Logic
food_demand = []

for i in range(n):

    if (
        customer_traffic[i] > 700 or
        daily_sales[i] > 70000 or
        festival_day[i] == 'Yes'
    ):
        food_demand.append("High")

    elif (
        customer_traffic[i] > 300
    ):
        food_demand.append("Medium")

    else:
        food_demand.append("Low")

# Create DataFrame
df = pd.DataFrame({
    'Season': season,
    'Festival_Day': festival_day,
    'Customer_Traffic': customer_traffic,
    'Daily_Sales': daily_sales,
    'Weekend': weekend,
    'Food_Demand': food_demand
})

# Save Dataset
df.to_csv("restaurant_food_demand.csv", index=False)

print("\n========== DATASET ==========\n")
print(df.head())

# =========================================================
# SEASONAL SALES ANALYSIS
# =========================================================

print("\n========== SEASONAL SALES ANALYSIS ==========\n")

seasonal_sales = df.groupby('Season')['Daily_Sales'].mean()

print(seasonal_sales)

# Plot Seasonal Sales
plt.figure(figsize=(8,5))

seasonal_sales.plot(kind='bar')

plt.title("Average Seasonal Sales")
plt.xlabel("Season")
plt.ylabel("Average Sales")

plt.show()

# =========================================================
# FESTIVAL DAY ANALYSIS
# =========================================================

print("\n========== FESTIVAL DAY ANALYSIS ==========\n")

festival_sales = df.groupby('Festival_Day')['Daily_Sales'].mean()

print(festival_sales)

# Plot Festival Analysis
plt.figure(figsize=(6,5))

festival_sales.plot(kind='bar')

plt.title("Festival vs Non-Festival Sales")
plt.xlabel("Festival Day")
plt.ylabel("Average Sales")

plt.show()

# =========================================================
# CUSTOMER TRAFFIC ANALYSIS
# =========================================================

print("\n========== CUSTOMER TRAFFIC ANALYSIS ==========\n")

print("Maximum Traffic :", df['Customer_Traffic'].max())
print("Minimum Traffic :", df['Customer_Traffic'].min())
print("Average Traffic :", round(df['Customer_Traffic'].mean(), 2))

# Customer Traffic Graph
plt.figure(figsize=(10,5))

plt.plot(df['Customer_Traffic'][:100])

plt.title("Customer Traffic Monitoring")
plt.xlabel("Day")
plt.ylabel("Customer Count")

plt.show()

# =========================================================
# DATA PREPROCESSING
# =========================================================

encoder = LabelEncoder()

df['Season'] = encoder.fit_transform(df['Season'])
df['Festival_Day'] = encoder.fit_transform(df['Festival_Day'])
df['Weekend'] = encoder.fit_transform(df['Weekend'])
df['Food_Demand'] = encoder.fit_transform(df['Food_Demand'])

# =========================================================
# FEATURES AND TARGET
# =========================================================

X = df.drop("Food_Demand", axis=1)
y = df["Food_Demand"]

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
# FOOD DEMAND PREDICTION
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
# NEW FOOD DEMAND PREDICTION
# =========================================================

# Example Restaurant Data
new_data = pd.DataFrame({
    'Season': [1],
    'Festival_Day': [1],
    'Customer_Traffic': [850],
    'Daily_Sales': [85000],
    'Weekend': [1]
})

prediction = model.predict(new_data)

# Decode Prediction
demand_label = {
    0: "High",
    1: "Low",
    2: "Medium"
}

print("\n========== FOOD DEMAND PREDICTION ==========\n")

print("Predicted Demand :", demand_label[prediction[0]])

# =========================================================
# INVENTORY PLANNING DASHBOARD
# =========================================================

print("\n========== INVENTORY PLANNING DASHBOARD ==========\n")

if demand_label[prediction[0]] == "High":

    print("""
    HIGH DEMAND INVENTORY PLAN
    ---------------------------
    1. Increase raw material stock
    2. Prepare extra food items
    3. Increase staff availability
    4. Monitor fast-selling items
    5. Maintain emergency stock
    """)

elif demand_label[prediction[0]] == "Medium":

    print("""
    MEDIUM DEMAND INVENTORY PLAN
    -----------------------------
    1. Maintain standard stock
    2. Monitor daily usage
    3. Moderate staff scheduling
    """)

else:

    print("""
    LOW DEMAND INVENTORY PLAN
    --------------------------
    1. Reduce inventory purchase
    2. Avoid food wastage
    3. Maintain minimum stock
    """)

# =========================================================
# DEMAND REPORT GENERATION
# =========================================================

high_demand = len(df[df['Food_Demand'] == 0])
low_demand = len(df[df['Food_Demand'] == 1])
medium_demand = len(df[df['Food_Demand'] == 2])

report = pd.DataFrame({
    'High_Demand_Days': [high_demand],
    'Medium_Demand_Days': [medium_demand],
    'Low_Demand_Days': [low_demand]
})

report.to_excel(
    "restaurant_inventory_report.xlsx",
    index=False
)

print("\nInventory Planning Report Generated Successfully")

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

plt.title("Restaurant Food Demand Prediction Decision Tree")

plt.show()

# =========================================================
# FOOD DEMAND DISTRIBUTION GRAPH
# =========================================================

plt.figure(figsize=(7,5))

demand_counts = report.T[0]

demand_counts.plot(kind='bar')

plt.title("Food Demand Distribution")
plt.xlabel("Demand Category")
plt.ylabel("Count")

plt.show()

# =========================================================
# END OF PROJECT
# =========================================================