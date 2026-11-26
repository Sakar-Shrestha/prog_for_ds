"""
preprocess.py
-------------
Data Preprocessing & Feature Engineering for Hypertension Dataset.

This script cleans the raw dataset and prepares it for the Streamlit dashboard.
Instead of mechanically replacing missing values with mean or mode, each decision
is justified by clinical context and ethics:

1. Alcohol_Consumption:
   - Over 27% (1,368 patients) are missing.
   - Replacing these with the mode ("Occasional") would falsely assume over a
     quarter of patients drink alcohol, which could misclassify teetotalers or
     patients who were simply never screened.
   - We replace missing values with "Not Recorded".

2. Salt_Intake & Stress_Level:
   - These are subjective, self-reported lifestyle habits. A clinician cannot
     guess how stressed a patient feels or how much salt they consume.
   - We replace missing values with "Not Reported".

3. Lab Tests & Physical Measurements (Creatinine, Glucose, Cholesterol, Waist, Sleep):
   - In medical practice, you must never invent lab results. Guessing a patient's
     creatinine or blood sugar could be dangerous in real life.
   - We leave these missing values as NaN so that clinical analyses only look at
     patients who actually had blood tests or measurements taken.

4. Feature Engineering:
   - Pulse_Pressure: Systolic - Diastolic (arterial stiffness marker).
   - MAP: Mean Arterial Pressure (average blood pressure in one heartbeat).
   - Age_Group: cohorts from young adults to seniors.
   - BMI_Category: standard WHO categories.
   - Waist_Risk: gender-specific UK NICE thresholds (Men >102cm, Women >88cm).
     If waist was not measured, it is labeled "Not Measured".
"""

import pandas as pd

# ── 1. Load the raw dataset ──────────────────────────────────────────
raw_df = pd.read_csv("hypertension_dataset_5000.csv")
print("Raw dataset loaded successfully.")
print(f"Shape: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns\n")

# ── 2. Check missing values ──────────────────────────────────────────
print("Missing values in raw data:")
missing = raw_df.isnull().sum()
print(missing[missing > 0])
print()

# ── 3. Handle Missing Values with Clinical Justification ──────────────

# Alcohol: DO NOT use mode. 1,368 patients (27.4%) are missing.
# Forcing them into "Occasional" would fabricate drinking habits.
# We label them "Not Recorded" to preserve clinical truth.
raw_df["Alcohol_Consumption"] = raw_df["Alcohol_Consumption"].fillna("Not Recorded")
print("Alcohol_Consumption: filled missing with 'Not Recorded'")

# Salt intake: subjective dietary report. We do not guess patient diet.
raw_df["Salt_Intake"] = raw_df["Salt_Intake"].fillna("Not Reported")
print("Salt_Intake: filled missing with 'Not Reported'")

# Stress level: subjective mental health report. We do not guess stress.
raw_df["Stress_Level"] = raw_df["Stress_Level"].fillna("Not Reported")
print("Stress_Level: filled missing with 'Not Reported'")

# Note on Lab tests & Physical measurements:
# We intentionally DO NOT fill Creatinine, Glucose, Cholesterol, Waist Circumference,
# or Sleep Hours with mean or median. In healthcare, fabricating lab numbers introduces
# false data. Our analysis will look at actual recorded observations for each test.
print("Lab tests & Waist: kept original NaNs (will not invent medical test results)\n")

# ── 4. Remove Duplicate Rows ─────────────────────────────────────────
initial_count = len(raw_df)
raw_df = raw_df.drop_duplicates()
print(f"Duplicate records removed: {initial_count - len(raw_df)}\n")

# ── 5. Feature Engineering (Clinically Meaningful Features) ───────────
print("Engineering new clinical features...")

# Feature 1: Pulse Pressure (Systolic - Diastolic)
# Normal is around 40 mmHg. Values over 50-60 mmHg indicate stiff arteries.
raw_df["Pulse_Pressure"] = raw_df["Systolic_BP_mmHg"] - raw_df["Diastolic_BP_mmHg"]

# Feature 2: Mean Arterial Pressure (MAP)
# Represents the average pressure pushing blood through organs.
# from wikipedia: MAP = Diastolic + (Systolic - Diastolic)/3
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

# Feature 5: Central Adiposity Risk (UK NICE Gender-Specific Waist Cut-offs)
# Men: >102 cm = High Risk; Women: >88 cm = High Risk.
# If waist was not measured, we honestly label it "Not Measured".
def check_waist_risk(row):
    waist = row["Waist_Circumference_cm"]
    if pd.isnull(waist):
        return "Not Measured"
    if row["Gender"] == "Male":
        return "High Risk (>102cm)" if waist > 102 else "Normal (<=102cm)"
    else:
        return "High Risk (>88cm)" if waist > 88 else "Normal (<=88cm)"

raw_df["Waist_Risk"] = raw_df.apply(check_waist_risk, axis=1)

print("Engineered: Pulse_Pressure, MAP, Age_Group, BMI_Category, Waist_Risk\n")

# ── 6. Save Cleaned Dataset ──────────────────────────────────────────
cleaned_file_path = "hypertension_cleaned.csv"
raw_df.to_csv(cleaned_file_path, index=False)

print(f"Cleaned dataset saved to: {cleaned_file_path}")
print(f"Final shape: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
