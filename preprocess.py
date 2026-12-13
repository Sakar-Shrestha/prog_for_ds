"""
preprocess.py
Cleans the hypertension dataset and adds new clinical columns.

Why I handle missing values this way:
1. Alcohol_Consumption (27.4% missing): There is no "None" option in the raw
   file, and the blank rows have a lower HTN rate (29.3%) than Occasional
   (32.4%). I label them "None / Not Recorded" instead of guessing with mode.
2. Salt_Intake and Stress_Level: These are self-reported habits, so I label
   blanks as "Not Reported".
3. Lab tests and waist size: I leave missing numbers as NaN so I do not
   make up medical test results. I also add _Missing flag columns (1 or 0).
4. Encoding without scaling: I convert categories to numbers for analysis,
   but keep original units (like mmHg and mg/dL) as asked in Task 2b.
"""

import pandas as pd


def load_data(filepath):
    """Load the CSV file and drop any exact duplicate rows."""
    df = pd.read_csv(filepath)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns (removed {removed} duplicates).")
    return df


def handle_missing_values(df):
    """Add missingness flags and label missing category values honestly."""
    df = df.copy()

    cols_with_missing = [
        "Alcohol_Consumption",
        "Salt_Intake",
        "Stress_Level",
        "Waist_Circumference_cm",
        "Sleep_Hours",
        "Creatinine_mg_dL",
        "Fasting_Glucose_mg_dL",
        "Cholesterol_mg_dL",
    ]
    for col in cols_with_missing:
        df[f"{col}_Missing"] = df[col].isnull().astype(int)

    # Do not guess drinking, salt, or stress habits
    df["Alcohol_Consumption"] = df["Alcohol_Consumption"].fillna("None / Not Recorded")
    df["Salt_Intake"] = df["Salt_Intake"].fillna("Not Reported")
    df["Stress_Level"] = df["Stress_Level"].fillna("Not Reported")

    return df


def encode_categories(df):
    """Turn text categories into numbers without scaling."""
    df = df.copy()

    # Ordered number maps (-1 means not reported)
    salt_map = {"Low": 0, "Normal": 1, "High": 2, "Very High": 3, "Not Reported": -1}
    activity_map = {"Sedentary": 0, "Light": 1, "Moderate": 2, "Active": 3}
    stress_map = {"Low": 0, "Moderate": 1, "High": 2, "Very High": 3, "Not Reported": -1}
    alcohol_map = {"None / Not Recorded": 0, "Occasional": 1, "Moderate": 2, "Heavy": 3}

    df["Salt_Code"] = df["Salt_Intake"].map(salt_map)
    df["Activity_Code"] = df["Physical_Activity"].map(activity_map)
    df["Stress_Code"] = df["Stress_Level"].map(stress_map)
    df["Alcohol_Code"] = df["Alcohol_Consumption"].map(alcohol_map)

    # Simple 1/0 columns for target and nominal categories
    df["HTN_Binary"] = (df["Hypertension"] == "Yes").astype(int)
    df["Family_History_Binary"] = (df["Family_History_HTN"] == "Yes").astype(int)
    df["Is_Male"] = (df["Gender"] == "Male").astype(int)
    df["Smoking_Former"] = (df["Smoking_Status"] == "Former").astype(int)
    df["Smoking_Current"] = (df["Smoking_Status"] == "Current").astype(int)

    return df


def get_age_group(age):
    """Put age into 4 simple groups."""
    if age < 35:
        return "Under 35"
    elif age < 50:
        return "35-49"
    elif age < 65:
        return "50-64"
    else:
        return "65+"


def get_bmi_category(bmi):
    """Standard WHO BMI groups."""
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25.0:
        return "Normal"
    elif bmi < 30.0:
        return "Overweight"
    else:
        return "Obese"


def get_sleep_category(hours):
    """Group sleep hours into clinical bands."""
    if pd.isnull(hours):
        return "Not Recorded"
    elif hours < 6.0:
        return "<6 h"
    elif hours < 7.0:
        return "6-6.9 h"
    elif hours <= 9.0:
        return "7-9 h"
    else:
        return ">9 h"


def get_nice_waist_risk(row):
    """UK NICE waist risk levels by gender."""
    waist = row["Waist_Circumference_cm"]
    if pd.isnull(waist):
        return "Not Measured"

    if row["Gender"] == "Male":
        if waist >= 102:
            return "High Risk"
        elif waist >= 94:
            return "Increased Risk"
        else:
            return "Normal"
    else:
        if waist >= 88:
            return "High Risk"
        elif waist >= 80:
            return "Increased Risk"
        else:
            return "Normal"


def engineer_features(df):
    """Add new clinical columns using original units."""
    df = df.copy()

    # Pulse Pressure = Systolic - Diastolic (shows artery stiffness)
    df["Pulse_Pressure"] = df["Systolic_BP_mmHg"] - df["Diastolic_BP_mmHg"]

    # Mean Arterial Pressure (MAP) = Diastolic + (Pulse Pressure / 3)
    df["MAP"] = (df["Diastolic_BP_mmHg"] + (df["Pulse_Pressure"] / 3.0)).round(1)

    # Compare against UK NICE 140/90 cut-off (dataset uses 130/80)
    uk_htn = (df["Systolic_BP_mmHg"] >= 140) | (df["Diastolic_BP_mmHg"] >= 90)
    df["UK_NICE_HTN"] = uk_htn.map({True: "Yes", False: "No"})

    df["Age_Group"] = df["Age"].apply(get_age_group)
    df["BMI_Category"] = df["BMI"].apply(get_bmi_category)
    df["Sleep_Category"] = df["Sleep_Hours"].apply(get_sleep_category)
    df["Waist_Risk"] = df.apply(get_nice_waist_risk, axis=1)

    # Count of 6 lifestyle risk habits per patient
    risks = (
        df["Salt_Intake"].isin(["High", "Very High"]).astype(int)
        + (df["Physical_Activity"] == "Sedentary").astype(int)
        + df["Alcohol_Consumption"].isin(["Moderate", "Heavy"]).astype(int)
        + (df["Smoking_Status"] == "Current").astype(int)
        + df["Stress_Level"].isin(["High", "Very High"]).astype(int)
        + (df["Sleep_Hours"] < 6.0).fillna(False).astype(int)
    )
    df["Lifestyle_Risk_Group"] = risks.apply(lambda x: "4+" if x >= 4 else str(x))

    return df


def main():
    raw_path = "hypertension_dataset_5000.csv"
    clean_path = "hypertension_cleaned.csv"

    df = load_data(raw_path)
    df = handle_missing_values(df)
    df = encode_categories(df)
    df = engineer_features(df)

    df.to_csv(clean_path, index=False)
    print(f"Saved cleaned dataset to {clean_path} ({df.shape[0]} rows, {df.shape[1]} columns).")


if __name__ == "__main__":
    main()
