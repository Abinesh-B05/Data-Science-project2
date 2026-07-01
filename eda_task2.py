import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Step 1: Ensure output folder exists
os.makedirs("../output/charts", exist_ok=True)

# Step 2: Load dataset (absolute path or relative)
data = pd.read_csv(r"E:\data-science-project\data\train.csv")

# Step 3: Inspect dataset
print("Dataset Info:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())

# Step 4: Data Cleaning
# Fill missing Age with median
data['Age'].fillna(data['Age'].median(), inplace=True)

# Fill missing Embarked with mode
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many missing values)
if 'Cabin' in data.columns:
    data.drop('Cabin', axis=1, inplace=True)

# Convert categorical Sex to numeric
data['Sex'] = data['Sex'].map({'male':0, 'female':1})

# Step 5: Exploratory Data Analysis (EDA)

# Age Distribution
plt.figure(figsize=(8,6))
sns.histplot(data['Age'], bins=20, kde=True, color='skyblue')
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("../output/charts/age_distribution.png")
plt.show()

# Survival by Gender
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=data, palette='pastel')
plt.title("Survival Count by Gender")
plt.xlabel("Gender (0=Male, 1=Female)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("../output/charts/survival_by_gender.png")
plt.show()

# Survival by Passenger Class
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=data, palette='muted')
plt.title("Survival Count by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("../output/charts/survival_by_class.png")
plt.show()

# Fare Distribution
plt.figure(figsize=(8,6))
sns.histplot(data['Fare'], bins=30, kde=True, color='orange')
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("../output/charts/fare_distribution.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("../output/charts/correlation_heatmap.png")
plt.show()

# Step 6: Save cleaned dataset
data.to_csv("../output/cleaned_titanic.csv", index=False)
print("\n✅ Cleaned dataset saved to ../output/cleaned_titanic.csv")
