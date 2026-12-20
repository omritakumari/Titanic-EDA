
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid")

# Create images folder if it does not exist
os.makedirs("images", exist_ok=True)

# 1. Load Dataset
df = pd.read_csv("data/titanic_cleaned.csv")

print("\n========== DATASET FIRST 5 ROWS ==========")
print(df.head())

# 2. Dataset Information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 3. Statistical Summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 4. Missing Values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 5. Duplicate Analysis
print("\n========== DUPLICATE ROWS ==========")
print("Total Duplicates:", df.duplicated().sum())

# 6. Handle Missing Values
if "age" in df.columns:
    df["age"] = df["age"].fillna(df["age"].median())

if "embarked" in df.columns:
    df["embarked"] = df["embarked"].fillna(
        df["embarked"].mode()[0]
    )

# Preserve all 891 passenger records
print("\n========== CLEANED DATA ==========")
print(df.isnull().sum())

print("Dataset Shape:", df.shape)

# 7. Gender-wise Survival Analysis
print("\n========== SURVIVAL BY GENDER ==========")
print(df.groupby("sex")["survived"].mean())

# 8. Passenger Class Analysis
print("\n========== SURVIVAL BY CLASS ==========")
print(df.groupby("pclass")["survived"].mean())

# 9. Aggregation Analysis
print("\n========== AGGREGATION ANALYSIS ==========")
print(df.groupby("pclass").agg({
    "age": "mean",
    "fare": "mean",
    "survived": "mean"
}))

# 10. Correlation Matrix
numeric_df = df.select_dtypes(include=["number"])
correlation = numeric_df.corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation)

# 11. Survival Count Graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="survived")
plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("images/survival_count.png")
plt.close()

# 12. Gender Survival Graph
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="sex", y="survived")
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("images/gender_survival.png")
plt.close()

# 13. Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Titanic Correlation Heatmap")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.close()

# Save Final Cleaned Dataset
df.to_csv("data/titanic_cleaned_final.csv", index=False)

print("\n====================================")
print("     TITANIC EDA PROJECT COMPLETED")
print("====================================")
print("Final dataset saved successfully!")
print("Dataset Shape:", df.shape)
print("All analysis completed successfully!")
