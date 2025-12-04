import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create output folders
os.makedirs("output/plots", exist_ok=True)

# Load dataset
df = sns.load_dataset("titanic")

print("\n--- First 5 Rows ---")
print(df.head())

# ----------------------------
# 1️⃣ Data Cleaning
# ----------------------------

# Remove columns with too many missing values
df = df.drop(columns=["deck"])

# Fill missing age with median
df["age"] = df["age"].fillna(df["age"].median())

# Fill embarked with mode
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# Fill embarked_town with mode
df["embarked_town"] = df["embarked_town"].fillna(df["embarked_town"].mode()[0])

# Drop rows where alone is missing (rare)
df = df.dropna(subset=["alone"])

# Convert categorical → numeric
df["sex"] = df["sex"].map({"male": 0, "female": 1})
df["alone"] = df["alone"].astype(int)

# ----------------------------
# 2️⃣ Feature Engineering
# ----------------------------

# Create new feature: Family Size
df["family_size"] = df["sibsp"] + df["parch"] + 1

# Create age groups
df["age_group"] = pd.cut(df["age"],
                         bins=[0, 12, 18, 40, 60, 120],
                         labels=["Child", "Teen", "Adult", "Middle Age", "Senior"])

# Convert age_group to numeric
df["age_group_code"] = df["age_group"].cat.codes

# ----------------------------
# 3️⃣ Exploratory Data Analysis (EDA)
# ----------------------------

# Survival countplot
plt.figure(figsize=(6,4))
sns.countplot(x="survived", data=df)
plt.title("Survival Count")
plt.savefig("output/plots/survival_count.png")
plt.close()

# Survival by sex
plt.figure(figsize=(6,4))
sns.countplot(x="sex", hue="survived", data=df)
plt.title("Survival by Sex")
plt.savefig("output/plots/survival_by_sex.png")
plt.close()

# Age distribution
plt.figure(figsize=(6,4))
sns.histplot(df["age"], bins=30)
plt.title("Age Distribution")
plt.savefig("output/plots/age_distribution.png")
plt.close()

# ----------------------------
# 4️⃣ Save Cleaned + Feature Engineered Dataset
# ----------------------------

df.to_csv("output/cleaned_titanic.csv", index=False)

print("\nDataset cleaned and saved to output/cleaned_titanic.csv")
print("Plots saved to output/plots/")