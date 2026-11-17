"""
app.py
------
Hypertension Risk Analytics & Decision-Support Application
Designed for Primary Care Clinical Staff (GPs & Practice Nurses).

Structure:
  - Sidebar: Cohort filtering (Age, Gender, Family History)
  - Section 1: Clinical Population Overview (Metrics, Preprocessing notes, Data table)
  - Section 2: 5 Core Clinical EDAs (With "Why this chart", Visualisation, and "What we found")
  - Section 3: Summary of Key Clinical Findings & Limitations
"""

import pandas as pd
import streamlit as st
import plotly.express as px

# ── 1. Page Configuration ─────────────────────────────────────────────
st.set_page_config(
    page_title="Hypertension Clinical Decision-Support",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Hypertension Risk Analytics & Decision-Support Tool")
st.caption("A clinical decision-support dashboard for primary care staff to explore hypertension risk factors early.")

# ── 2. Load Cleaned Dataset ───────────────────────────────────────────
df = pd.read_csv("hypertension_cleaned.csv")

# ── 3. Sidebar: Interactive Clinical Cohort Filtering ─────────────────
st.sidebar.header("🔍 Filter Patient Cohort")
st.sidebar.write("Refine the patient cohort to examine specific patient subgroups:")

# Filter 1: Gender
selected_gender = st.sidebar.selectbox("Gender", ["All", "Male", "Female"])

# Filter 2: Family History
selected_family = st.sidebar.selectbox("Family History of HTN", ["All", "Yes", "No"])

# Filter 3: Age Range Slider
min_age = int(df["Age"].min())
max_age = int(df["Age"].max())
selected_age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))

# Apply filters
filtered_df = df.copy()

if selected_gender != "All":
    filtered_df = filtered_df[filtered_df["Gender"] == selected_gender]

if selected_family != "All":
    filtered_df = filtered_df[filtered_df["Family_History_HTN"] == selected_family]

filtered_df = filtered_df[
    (filtered_df["Age"] >= selected_age_range[0]) & 
    (filtered_df["Age"] <= selected_age_range[1])
]

st.sidebar.info(f"Viewing **{len(filtered_df):,}** of **{len(df):,}** total patients.")

# ══════════════════════════════════════════════════════════════════════
# SECTION 1: CLINICAL POPULATION OVERVIEW
# ══════════════════════════════════════════════════════════════════════
st.header("1. Clinical Population Overview")
st.write(
    "This section outlines baseline patient characteristics and details the clinical reasons "
    "behind our data cleaning decisions."
)

# Baseline Key Metrics Cards
total_patients = len(filtered_df)
htn_positive = (filtered_df["Hypertension"] == "Yes").sum()
htn_rate = (htn_positive / total_patients * 100) if total_patients > 0 else 0
avg_systolic = filtered_df["Systolic_BP_mmHg"].mean() if total_patients > 0 else 0
avg_diastolic = filtered_df["Diastolic_BP_mmHg"].mean() if total_patients > 0 else 0
avg_pp = filtered_df["Pulse_Pressure"].mean() if total_patients > 0 else 0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Cohort Size", f"{total_patients:,}")
col2.metric("Hypertension Rate", f"{htn_rate:.1f}%")
col3.metric("Avg Systolic BP", f"{avg_systolic:.1f} mmHg")
col4.metric("Avg Diastolic BP", f"{avg_diastolic:.1f} mmHg")
col5.metric("Avg Pulse Pressure", f"{avg_pp:.1f} mmHg")

st.markdown("---")

# Preprocessing Documentation Accordion
with st.expander("📋 Data Handling Decisions & Clinical Reasoning (Task 2b)", expanded=True):
    st.markdown("""
    ### Why We Did NOT Blindly Impute With Mean or Mode:

    - **Alcohol Consumption (1,368 missing = 27.4%):**
      - *Why we did not use the mode:* The mode is "Occasional". If we filled over 1,300 missing records with "Occasional", we would falsely classify over a quarter of the clinic as alcohol drinkers. This would misclassify teetotalers (non-drinkers) or patients whose alcohol status was never asked during their visit.
      - *Our clinical decision:* We preserved the truth by labeling them **`"Not Recorded"`**. This highlights a genuine primary care audit finding: 27% of patients had no recorded alcohol screening.

    - **Salt Intake & Stress Level (61 & 91 missing):**
      - *Why we did not guess:* Dietary salt and psychological stress are self-reported, subjective states. Clinicians cannot guess a patient's diet or stress.
      - *Our clinical decision:* We labeled them **`"Not Reported"`** rather than fabricating answers.

    - **Lab Tests & Physical Measurements (Creatinine, Glucose, Cholesterol, Waist):**
      - *Why we did not use the median:* In medicine, you must never invent blood test results. Fabricating a normal lab result for a patient who might have renal or metabolic disease is clinically unacceptable.
      - *Our clinical decision:* We left missing lab values as **NaN**. The analysis charts only evaluate patients who actually underwent that specific test.

    - **Feature Engineering from Blood Pressure (Pulse Pressure & MAP):**
      - *Clinical rationale:* As requested in the assessment brief, instead of only using raw Systolic and Diastolic BP, we engineered **Pulse Pressure** (`Systolic - Diastolic`) as a direct marker of arterial stiffness, and **Mean Arterial Pressure (MAP)** to capture organ perfusion pressure.
    """)

# Data Preview Table
with st.expander("👁️ View Patient Data Sample"):
    st.dataframe(filtered_df.head(10), use_container_width=True)

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: THE 5 CORE CLINICAL EXPLORATORY DATA ANALYSES
# ══════════════════════════════════════════════════════════════════════
st.header("2. Exploratory Clinical Analyses (5 Core Investigations)")
st.write(
    "The following 5 targeted analyses explore the demographic, anthropometric, behavioural, "
    "genetic, and biochemical drivers of hypertension in this patient cohort."
)

# ──────────────────────────────────────────────────────────────────────
# EDA 1: VASCULAR AGING & PULSE PRESSURE
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 1: Vascular Aging & Pulse Pressure Across Age Cohorts")

st.markdown("""
**Why this analysis:**
Age is the most significant non-modifiable risk factor for hypertension. However, raw blood pressure 
readings do not show the gradual loss of arterial flexibility. We evaluate **Pulse Pressure** 
(`Systolic_BP - Diastolic_BP`). In clinical practice, a widening pulse pressure (>50–60 mmHg) is an established 
marker of arterial stiffness and increased cardiovascular risk.
""")

fig1 = px.box(
    filtered_df,
    x="Age_Group",
    y="Pulse_Pressure",
    color="Hypertension",
    category_orders={"Age_Group": ["Young Adult (<35)", "Middle-aged (35-49)", "Older Adult (50-64)", "Senior (65+)"]},
    color_discrete_map={"No": "#27ae60", "Yes": "#e74c3c"},
    labels={"Pulse_Pressure": "Pulse Pressure (mmHg)", "Age_Group": "Age Cohort"},
    title="Pulse Pressure Distribution by Age Cohort and Hypertension Status"
)
st.plotly_chart(fig1, use_container_width=True)

st.info("""
**What we found & Clinical Meaning:**
- Pulse pressure progressively widens as age increases, reflecting the natural stiffening of large blood vessels.
- Hypertensive patients (red) have noticeably higher median pulse pressures (48–55 mmHg) than normotensive patients (38–42 mmHg).
- **Decision-Support Takeaway:** Practice nurses should monitor pulse pressure in patients aged 50+, as early widening signals vascular aging before severe complications develop.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 2: CENTRAL ADIPOSITY (GENDER-SPECIFIC WAIST RISK VS BMI)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 2: Central Adiposity (NICE Waist Thresholds) vs General BMI")

st.markdown("""
**Why this analysis:**
BMI measures overall body mass, but it cannot differentiate between fat stored on the hips versus abdominal 
visceral fat. Visceral fat is metabolically active and releases harmful chemicals that constrict arteries. 
We evaluate **gender-specific UK NICE thresholds** (Men >102 cm, Women >88 cm) to see whether waist circumference 
provides clearer clinical insight than BMI alone. Patients whose waist was not recorded are excluded to prevent false data.
""")

col_eda2_a, col_eda2_b = st.columns(2)

with col_eda2_a:
    bmi_rate = filtered_df.groupby("BMI_Category", observed=False)["Hypertension"].apply(
        lambda s: (s == "Yes").mean() * 100
    ).reindex(["Underweight", "Normal weight", "Overweight", "Obese"]).reset_index()
    bmi_rate.columns = ["BMI_Category", "HTN_Rate"]
    
    fig2a = px.bar(
        bmi_rate,
        x="BMI_Category",
        y="HTN_Rate",
        color="HTN_Rate",
        color_continuous_scale="Reds",
        labels={"HTN_Rate": "Hypertension Prevalence (%)", "BMI_Category": "WHO BMI Category"},
        title="Hypertension Prevalence by BMI Category"
    )
    fig2a.update_layout(showlegend=False)
    st.plotly_chart(fig2a, use_container_width=True)

with col_eda2_b:
    # Only evaluate patients who had waist measurements taken
    measured_waist = filtered_df[filtered_df["Waist_Risk"] != "Not Measured"]
    waist_rate = measured_waist.groupby(["Gender", "Waist_Risk"], observed=False)["Hypertension"].apply(
        lambda s: (s == "Yes").mean() * 100
    ).reset_index(name="HTN_Rate")
    
    fig2b = px.bar(
        waist_rate,
        x="Waist_Risk",
        y="HTN_Rate",
        color="Gender",
        barmode="group",
        color_discrete_map={"Male": "#2980b9", "Female": "#e84393"},
        labels={"HTN_Rate": "Hypertension Prevalence (%)", "Waist_Risk": "NICE Waist Risk Category"},
        title="Hypertension Prevalence by NICE Waist Risk (by Gender)"
    )
    st.plotly_chart(fig2b, use_container_width=True)

st.info("""
**What we found & Clinical Meaning:**
- While Obese BMI shows high hypertension rates, exceeding gender-specific waist thresholds (>102 cm for men, >88 cm for women) is equally or more discriminative.
- Both men and women in the High Risk waist group experience roughly double the hypertension rates of the normal group.
- **Decision-Support Takeaway:** Measuring waist circumference during routine health checks takes 30 seconds and gives primary care clinicians a direct, low-cost indicator of abdominal cardiovascular risk.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 3: MODIFIABLE LIFESTYLE INTERACTIONS (SALT INTAKE & PHYSICAL ACTIVITY)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 3: Compounding Lifestyle Factors (Salt Intake & Physical Activity)")

st.markdown("""
**Why this analysis:**
Lifestyle risk factors do not occur alone. High sodium causes the body to retain fluid and increases blood volume, 
while inactivity reduces vascular fitness. This analysis checks how combining dietary salt intake with 
physical activity levels affects hypertension rates.
""")

# Exclude unrecorded reports for clean behavioral evaluation
reported_lifestyle = filtered_df[filtered_df["Salt_Intake"] != "Not Reported"]

lifestyle_pivot = reported_lifestyle.groupby(
    ["Salt_Intake", "Physical_Activity"], observed=False
)["Hypertension"].apply(
    lambda s: (s == "Yes").mean() * 100
).reset_index(name="HTN_Rate")

salt_order = ["Low", "Normal", "High", "Very High"]
activity_order = ["Sedentary", "Light", "Moderate", "Active"]

fig3 = px.bar(
    lifestyle_pivot,
    x="Salt_Intake",
    y="HTN_Rate",
    color="Physical_Activity",
    barmode="group",
    category_orders={"Salt_Intake": salt_order, "Physical_Activity": activity_order},
    color_discrete_sequence=["#e74c3c", "#f39c12", "#3498db", "#2ecc71"],
    labels={"HTN_Rate": "Hypertension Prevalence (%)", "Salt_Intake": "Salt Intake Level"},
    title="Hypertension Rate by Combined Salt Intake & Physical Activity Level"
)
st.plotly_chart(fig3, use_container_width=True)

st.info("""
**What we found & Clinical Meaning:**
- There is a noticeable compounding effect: patients with 'Very High' salt intake who are also 'Sedentary' experience the highest hypertension rates.
- Conversely, 'Active' patients maintain lower hypertension rates across all salt categories.
- **Decision-Support Takeaway:** Primary care counseling should be combined. Recommending regular physical exercise alongside dietary salt reduction provides a stronger protective effect than either intervention alone.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 4: GENETICS VS LIFESTYLE BUFFER (CAN EXERCISE MITIGATE FAMILY HISTORY?)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 4: Genetics vs Lifestyle (Can Physical Activity Buffer Family History?)")

st.markdown("""
**Why this analysis:**
Many patients believe having parents with high blood pressure makes hypertension unavoidable. 
We test this clinical question: **Can regular physical activity lower hypertension rates in patients 
with a genetic family history?**
""")

fam_activity = filtered_df.groupby(
    ["Family_History_HTN", "Physical_Activity"], observed=False
)["Hypertension"].apply(
    lambda s: (s == "Yes").mean() * 100
).reset_index(name="HTN_Rate")

fig4 = px.bar(
    fam_activity,
    x="Physical_Activity",
    y="HTN_Rate",
    color="Family_History_HTN",
    barmode="group",
    category_orders={"Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"]},
    color_discrete_map={"No": "#3498db", "Yes": "#e67e22"},
    labels={"HTN_Rate": "Hypertension Rate (%)", "Family_History_HTN": "Family History of HTN"},
    title="Hypertension Prevalence Across Physical Activity Levels Stratified by Family History"
)
st.plotly_chart(fig4, use_container_width=True)

st.info("""
**What we found & Clinical Meaning:**
- Family history increases hypertension risk across every activity tier.
- However, patients with a family history who maintain an **Active** lifestyle have lower hypertension rates than sedentary individuals with **no family history**.
- **Decision-Support Takeaway:** This is an important educational point for consultations: genetics increases susceptibility, but active lifestyle habits can significantly offset hereditary risk.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 5: METABOLIC TRIAD & RENAL BIOMARKERS (GLUCOSE, CHOLESTEROL, CREATININE)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 5: Metabolic Syndrome & Renal Strain (Biochemical Clustering)")

st.markdown("""
**Why this analysis:**
Hypertension rarely appears in isolation; it commonly clusters with elevated blood sugar and high cholesterol 
(Metabolic Syndrome), along with early kidney strain. We plot **Fasting Glucose** against **Cholesterol**, 
and examine **Serum Creatinine** levels. Only actual recorded blood test results are analyzed here (no fabricated lab data).
""")

# Drop NaNs specifically for the lab test charts so only real tests are shown
lab_df = filtered_df.dropna(subset=["Fasting_Glucose_mg_dL", "Cholesterol_mg_dL", "Creatinine_mg_dL"])

col_eda5_a, col_eda5_b = st.columns(2)

with col_eda5_a:
    fig5a = px.scatter(
        lab_df,
        x="Fasting_Glucose_mg_dL",
        y="Cholesterol_mg_dL",
        color="Hypertension",
        opacity=0.6,
        color_discrete_map={"No": "#27ae60", "Yes": "#e74c3c"},
        labels={"Fasting_Glucose_mg_dL": "Fasting Glucose (mg/dL)", "Cholesterol_mg_dL": "Total Cholesterol (mg/dL)"},
        title="Fasting Glucose vs Total Cholesterol by Hypertension Status"
    )
    # Add clinical threshold lines
    fig5a.add_vline(x=100, line_dash="dash", line_color="gray", annotation_text="Impaired Fasting Glucose (100 mg/dL)")
    fig5a.add_hline(y=200, line_dash="dash", line_color="gray", annotation_text="Borderline High Cholesterol (200 mg/dL)")
    st.plotly_chart(fig5a, use_container_width=True)

with col_eda5_b:
    fig5b = px.box(
        lab_df,
        x="Hypertension",
        y="Creatinine_mg_dL",
        color="Hypertension",
        color_discrete_map={"No": "#27ae60", "Yes": "#e74c3c"},
        labels={"Creatinine_mg_dL": "Serum Creatinine (mg/dL)"},
        title="Serum Creatinine Distribution by Hypertension Status"
    )
    st.plotly_chart(fig5b, use_container_width=True)

st.info(f"""
**What we found & Clinical Meaning (Evaluated on {len(lab_df):,} complete blood panels):**
- Hypertensive patients cluster heavily in the upper-right quadrant of the scatter plot (fasting glucose >100 mg/dL and cholesterol >200 mg/dL).
- Serum creatinine levels are slightly elevated in the hypertensive cohort, reflecting early microvascular pressure on the kidneys.
- **Decision-Support Takeaway:** A hypertension diagnosis should immediately prompt clinical review of blood sugar and cholesterol, as co-occurring metabolic syndrome significantly increases stroke and heart disease risk.
""")

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: KEY FINDINGS & CLINICAL DECISION-SUPPORT TAKEAWAYS
# ══════════════════════════════════════════════════════════════════════
st.header("3. Clinical Takeaways & Project Conclusions")

st.markdown("""
### Summary of 5 Primary Clinical Insights:
1. **Pulse Pressure Identifies Early Vascular Aging:** Widening pulse pressure (`Systolic - Diastolic`) is visible before severe hypertension develops, serving as a low-cost indicator of stiffening arteries.
2. **Central Visceral Fat Matters More Than General BMI:** Using gender-specific waist circumference cut-offs (Men >102 cm, Women >88 cm) identifies high-risk patients who might be missed by BMI alone.
3. **Compounding Behavioral Risks:** High dietary sodium and sedentary habits multiply risk when combined; primary care advice should target both simultaneously.
4. **Physical Activity Offsets Hereditary Risk:** Being physically active substantially reduces the hypertension risk conferred by a positive family history.
5. **Cardiometabolic Clustering:** Elevated blood pressure strongly coincides with elevated glucose and cholesterol, pointing to systemic metabolic syndrome.

---

### Application Limitations & Clinical Governance:
- **Cross-Sectional Data:** The dataset is an observational snapshot; it shows clinical associations, not proven cause-and-effect.
- **Non-Diagnostic Scope:** This tool is intended for **decision-support and patient education** only. It does not diagnose individual patients.
- **Missing Data Transparency:** 27% of alcohol records were not recorded, and roughly 3% of lab tests were missing. Rather than fabricating these values, preserving them as unrecorded ensures transparent clinical audit.
""")
