'''
Smart Scholarship Eligibility System
Objective
Identify eligible scholarship students.
Requirements
    Family income
    Attendance
    Academic marks
    Community category
    Eligibility prediction
    Government report generation
'''
# ============================================
# SMART SCHOLARSHIP ELIGIBILITY SYSTEM
# ============================================

# Install Required Libraries
# pip install pandas numpy scikit-learn matplotlib openpyxl

# ============================================
# IMPORT LIBRARIES
# ============================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn import tree

import matplotlib.pyplot as plt

# ============================================
# CREATE DATASET
# ============================================

np.random.seed(42)

n = 500

family_income = np.random.randint(20000, 500000, n)
attendance = np.random.randint(50, 100, n)
academic_marks = np.random.randint(35, 100, n)

community_category = np.random.choice(
    ['SC', 'ST', 'OBC', 'General'],
    n
)

eligibility = []

for i in range(n):

    if (
        family_income[i] <= 200000 and
        attendance[i] >= 75 and
        academic_marks[i] >= 60 and
        community_category[i] in ['SC', 'ST', 'OBC']
    ):
        eligibility.append(1)
    else:
        eligibility.append(0)

# Create DataFrame
df = pd.DataFrame({
    'Family_Income': family_income,
    'Attendance': attendance,
    'Academic_Marks': academic_marks,
    'Community_Category': community_category,
    'Eligibility': eligibility
})

# Save Dataset
df.to_csv("scholarship_students.csv", index=False)

print("\n===== DATASET CREATED =====\n")
print(df.head())

# ============================================
# DATA PREPROCESSING
# ============================================

encoder = LabelEncoder()

df['Community_Category'] = encoder.fit_transform(
    df['Community_Category']
)

print("\n===== PREPROCESSED DATA =====\n")
print(df.head())

# ============================================
# FEATURES AND TARGET
# ============================================

X = df.drop("Eligibility", axis=1)
y = df["Eligibility"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# TRAIN MACHINE LEARNING MODEL
# ============================================

model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# ============================================
# MODEL PREDICTION
# ============================================

y_pred = model.predict(X_test)

# ============================================
# MODEL EVALUATION
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====\n")
print("Accuracy:", accuracy)

print("\n===== CLASSIFICATION REPORT =====\n")
print(classification_report(y_test, y_pred))

# ============================================
# NEW STUDENT ELIGIBILITY PREDICTION
# ============================================

# Example Student
new_student = pd.DataFrame({
    'Family_Income': [120000],
    'Attendance': [88],
    'Academic_Marks': [78],
    'Community_Category': encoder.transform(['OBC'])
})

prediction = model.predict(new_student)

print("\n===== SCHOLARSHIP PREDICTION =====\n")

if prediction[0] == 1:
    print("Eligible for Scholarship")
else:
    print("Not Eligible for Scholarship")

# ============================================
# GOVERNMENT REPORT GENERATION
# ============================================

# Eligible Students
eligible_students = df[df['Eligibility'] == 1]

# Not Eligible Students
not_eligible_students = df[df['Eligibility'] == 0]

# Category Wise Report
category_report = eligible_students.groupby(
    'Community_Category'
).size()

print("\n===== GOVERNMENT REPORT =====\n")

print("Total Students:", len(df))
print("Eligible Students:", len(eligible_students))
print("Not Eligible Students:", len(not_eligible_students))

print("\nCategory Wise Eligible Students:\n")
print(category_report)

# Save Government Report
report = pd.DataFrame({
    'Total_Students': [len(df)],
    'Eligible_Students': [len(eligible_students)],
    'Not_Eligible_Students': [len(not_eligible_students)]
})

report.to_excel(
    "government_scholarship_report.xlsx",
    index=False
)

print("\nGovernment Report Generated Successfully")

# ============================================
# DECISION TREE VISUALIZATION
# ============================================

plt.figure(figsize=(20, 10))

tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Not Eligible", "Eligible"],
    filled=True
)

plt.title("Smart Scholarship Eligibility Decision Tree")

plt.show()

# ============================================
# END OF PROJECT
# ============================================
