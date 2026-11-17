"""
preprocess.py
-------------
Data Preprocessing & Feature Engineering for Hypertension Dataset.

Steps:
  1. Load raw data (hypertension_dataset_5000.csv)
  2. Handle missing values:
     - Numerical features -> median (resilient to extreme outliers)
     - Categorical features -> mode (most common value)
  3. Remove duplicates
  4. Feature Engineering (clinically motivated):
     - Pulse_Pressure: Systolic - Diastolic (key clinical marker of arterial stiffness)
     - MAP (Mean Arterial Pressure): Diastolic + (Pulse_Pressure / 3) (average organ perfusion pressure)
     - Age_Group: categorises lifespan into clear clinical cohorts
     - BMI_Category: standard WHO weight classification
     - Central_Adiposity_Risk: gender-specific waist thresholds based on UK NICE guidelines
  5. Save to hypertension_cleaned.csv
"""

import pandas as pd

# ── 1. Load the raw dataset ──────────────────────────────────────────
raw_df = pd.read_csv("hypertension_dataset_5000.csv")
print("Raw dataset loaded successfully.")
print(f"Initial shape: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns\n")

# ── 2. Handle Missing Values ─────────────────────────────────────────
print("Checking missing values before cleaning:")
missing_summary = raw_df.isnull().sum()
print(missing_summary[missing_summary > 0])
print()

# Numeric columns: fill with median (robust against outliers in clinical data)
num_cols = raw_df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    if raw_df[col].isnull().sum() > 0:
        median_val = raw_df[col].median()
        raw_df[col] = raw_df[col].fillna(median_val)
        print(f"Filled missing {col} with median: {round(median_val, 2)}")

# Categorical columns: fill with mode (most frequent category)
cat_cols = raw_df.select_dtypes(include=["object", "str"]).columns
for col in cat_cols:
    if raw_df[col].isnull().sum() > 0:
        mode_val = raw_df[col].mode()[0]
        raw_df[col] = raw_df[col].fillna(mode_val)
        print(f"Filled missing {col} with mode: {mode_val}")

print()

# ── 3. Remove Duplicate Rows ─────────────────────────────────────────
initial_count = len(raw_df)
raw_df = raw_df.drop_duplicates()
duplicates_removed = initial_count - len(raw_df)
print(f"Duplicate records removed: {duplicates_removed}\n")

# ── 4. Feature Engineering (Clinically Meaningful Features) ───────────
print("Engineering new clinical features...")

# Feature 1: Pulse Pressure (PP = Systolic - Diastolic)
# Clinical note: Pulse pressure > 50-60 mmHg indicates arterial stiffness and vascular aging.
raw_df["Pulse_Pressure"] = raw_df["Systolic_BP_mmHg"] - raw_df["Diastolic_BP_mmHg"]

# Feature 2: Mean Arterial Pressure (MAP)
# Clinical note: Represents average arterial pressure throughout one cardiac cycle.
raw_df["MAP"] = (raw_df["Diastolic_BP_mmHg"] + (raw_df["Pulse_Pressure"] / 3.0)).round(1)

# Feature 3: Age Groups (clinical life stages)
def categorize_age(age):
    if age < 35:
        return "Young Adult (<35)"
    elif age < 50:
        return "Middle-aged (35-49)"
    elif age < 65:
        return "Older Adult (50-64)"
    else:
        return "Senior (65+)"

raw_df["Age_Group"] = raw_df["Age"].apply(categorize_age)

# Feature 4: WHO BMI Categories
def categorize_bmi(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25.0:
        return "Normal weight"
    elif bmi < 30.0:
        return "Overweight"
    else:
        return "Obese"

raw_df["BMI_Category"] = raw_df["BMI"].apply(categorize_bmi)

# Feature 5: Central Adiposity Risk (UK NICE / WHO Gender-Specific Waist Cut-offs)
# Men: >102 cm = High Risk; Women: >88 cm = High Risk
def check_waist_risk(row):
    if row["Gender"] == "Male":
        return "High Risk (>102cm)" if row["Waist_Circumference_cm"] > 102 else "Normal (<=102cm)"
    else:
        return "High Risk (>88cm)" if row["Waist_Circumference_cm"] > 88 else "Normal (<=88cm)"

raw_df["Waist_Risk"] = raw_df.apply(check_waist_risk, axis=1)

print("Engineered columns: Pulse_Pressure, MAP, Age_Group, BMI_Category, Waist_Risk\n")

# ── 5. Save Cleaned Dataset ──────────────────────────────────────────
cleaned_file_path = "hypertension_cleaned.csv"
raw_df.to_csv(cleaned_file_path, index=False)

print(f"Final cleaned dataset shape: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
print(f"Saved cleaned data to: {cleaned_file_path}")
