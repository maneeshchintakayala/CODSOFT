# ==========================================
# TITANIC SURVIVAL PREDICTION
# CodSoft Data Science Internship
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("Titanic-Dataset.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

# ==========================================
# STEP 2: DATA CLEANING
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing Age values
df["Age"].fillna(df["Age"].median(), inplace=True)

# Fill missing Embarked values
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
df.drop("Cabin", axis=1, inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ==========================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class vs Survival")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# ==========================================
# STEP 4: FEATURE ENGINEERING
# ==========================================

# Create Family Size feature
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# ==========================================
# STEP 5: ENCODE CATEGORICAL VARIABLES
# ==========================================

label_encoder = LabelEncoder()

df["Sex"] = label_encoder.fit_transform(df["Sex"])
df["Embarked"] = label_encoder.fit_transform(df["Embarked"])

# Drop unnecessary columns
df.drop(["PassengerId",
         "Name",
         "Ticket"], axis=1, inplace=True)

print("\nProcessed Dataset:")
print(df.head())

# ==========================================
# STEP 6: DEFINE FEATURES & TARGET
# ==========================================

X = df.drop("Survived", axis=1)
y = df["Survived"]

# ==========================================
# STEP 7: TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ==========================================
# STEP 8: MODEL TRAINING
# ==========================================

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)

# ==========================================
# STEP 9: PREDICTIONS
# ==========================================

lr_pred = lr_model.predict(X_test)
dt_pred = dt_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# ==========================================
# STEP 10: EVALUATION
# ==========================================

print("\n========== LOGISTIC REGRESSION ==========")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print(confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

print("\n========== DECISION TREE ==========")
print("Accuracy:", accuracy_score(y_test, dt_pred))
print(confusion_matrix(y_test, dt_pred))
print(classification_report(y_test, dt_pred))

print("\n========== RANDOM FOREST ==========")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# ==========================================
# STEP 11: BEST MODEL
# ==========================================

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nBest Model: Random Forest")
print("Accuracy:", round(rf_accuracy*100,2), "%")

# ==========================================
# STEP 12: FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(8,5))
sns.barplot(
    x='Importance',
    y='Feature',
    data=importance
)
plt.title("Feature Importance")
plt.show()

# ==========================================
# STEP 13: SAMPLE PREDICTION
# ==========================================

sample_passenger = [[
    3,      # Pclass
    0,      # Sex (Male=0)
    22,     # Age
    1,      # SibSp
    0,      # Parch
    7.25,   # Fare
    2,      # Embarked
    2       # FamilySize
]]

prediction = rf_model.predict(sample_passenger)

if prediction[0] == 1:
    print("\nPassenger Predicted: SURVIVED")
else:
    print("\nPassenger Predicted: NOT SURVIVED")

print("\nProject Completed Successfully")