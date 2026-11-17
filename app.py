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
st.caption("A clinical exploration dashboard for primary care staff to identify hypertension risk patterns early.")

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
    "This section outlines the baseline clinical characteristics of the 5,000 primary care patients "
    "and documents key preprocessing choices made before statistical analysis."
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
with st.expander("📋 Data Handling & Feature Engineering Decisions (Task 2b Summary)"):
    st.markdown("""
    - **Missing Value Handling:** Missing numbers (`Waist_Circumference_cm`, `Creatinine`, `Glucose`, `Cholesterol`, `Sleep_Hours`) were imputed using the **median** rather than the mean to prevent distortion from clinical outliers. Missing categorical values (`Alcohol_Consumption`, `Salt_Intake`, `Stress_Level`) were imputed using the **mode**.
    - **No Normalisation / Scaling:** Consistent with guidelines, original clinical units (mmHg, mg/dL, cm) were preserved to maintain clear clinical interpretability.
    - **Engineered Clinical Feature 1 (Pulse Pressure):** Calculated as `Systolic_BP - Diastolic_BP`. Pulse pressure directly indicates arterial stiffness and vascular aging.
    - **Engineered Clinical Feature 2 (Mean Arterial Pressure - MAP):** Calculated as `Diastolic_BP + (Pulse_Pressure / 3)`. Represents average arterial perfusion pressure.
    - **Engineered Clinical Feature 3 (NICE Waist Risk):** Classified according to UK National Institute for Health and Care Excellence (NICE) guidelines: Men >102 cm and Women >88 cm denote high central adiposity risk.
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
Age is the primary non-modifiable risk factor for hypertension. However, raw blood pressure measurements 
do not capture the underlying vascular stiffening that occurs over time. In this analysis, we evaluate 
**Pulse Pressure** (`Systolic_BP - Diastolic_BP`) across age cohorts. Clinically, a widening pulse pressure 
(>50–60 mmHg) is an established indicator of large-artery stiffness and elevated cardiovascular mortality.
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
- Pulse pressure progressively widens with increasing age, reflecting gradual loss of arterial elasticity.
- In hypertensive patients (red), median pulse pressure exceeds 45–55 mmHg across middle-aged and senior groups, whereas normotensive patients (green) maintain tighter, healthier pulse pressures (~38–42 mmHg).
- **Decision-Support Takeaway:** Practice nurses should view a widening pulse pressure in patients over 50 as an early physiological signal of vascular remodeling, even prior to formal Stage 2 hypertension.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 2: CENTRAL ADIPOSITY (GENDER-SPECIFIC WAIST RISK VS BMI)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 2: Central Adiposity (NICE Waist Thresholds) vs General BMI")

st.markdown("""
**Why this analysis:**
While Body Mass Index (BMI) is widely used, it does not distinguish between subcutaneous fat and visceral 
(abdominal) fat. Visceral fat is metabolically active and secretes inflammatory cytokines that promote arterial 
constriction. We apply **gender-specific UK NICE thresholds** (Men >102 cm, Women >88 cm) to assess whether 
central adiposity identifies hypertension risk more effectively than general BMI categories.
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
    waist_rate = filtered_df.groupby(["Gender", "Waist_Risk"], observed=False)["Hypertension"].apply(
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
- Both Obese BMI and High Waist Circumference are strongly associated with higher hypertension rates.
- Patients exceeding gender-specific waist thresholds (>102 cm for men, >88 cm for women) show nearly double the hypertension prevalence compared to those with healthy waist measurements.
- **Decision-Support Takeaway:** Routine waist circumference measurements should be prioritized in primary care health checks alongside BMI, as central abdominal obesity provides a direct, low-cost marker of cardiovascular strain.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 3: MODIFIABLE LIFESTYLE INTERACTIONS (SALT INTAKE & PHYSICAL ACTIVITY)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 3: Compounding Lifestyle Factors (Salt Intake & Physical Activity)")

st.markdown("""
**Why this analysis:**
Lifestyle risk factors do not occur in isolation. High sodium intake causes fluid retention and elevated 
blood volume, while sedentary behaviour leads to endothelial dysfunction. This analysis evaluates the 
**interactive effect** of dietary salt and physical activity on hypertension risk.
""")

lifestyle_pivot = filtered_df.groupby(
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
- A clear compounding effect is evident: patients with 'Very High' salt intake who are simultaneously 'Sedentary' display the highest hypertension rates.
- Active individuals maintain lower hypertension prevalence even within high salt brackets, suggesting exercise provides a protective vascular buffer.
- **Decision-Support Takeaway:** Clinical advice must target dual interventions. Recommending dietary sodium restriction alongside structured physical activity produces greater preventive value than isolated dietary advice.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 4: GENETICS VS LIFESTYLE BUFFER (CAN EXERCISE MITIGATE FAMILY HISTORY?)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 4: Genetics vs Lifestyle (Can Physical Activity Buffer Family History?)")

st.markdown("""
**Why this analysis:**
Patients often assume that a positive family history of hypertension makes the condition inevitable. 
This analysis tests a direct clinical question: **Can regular physical activity lower hypertension 
rates among individuals with a genetic family history?**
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
- Family history confers a baseline increase in hypertension risk across every activity tier.
- However, patients with a positive family history who maintain an **Active** lifestyle have lower hypertension rates than sedentary individuals with **no family history**.
- **Decision-Support Takeaway:** This is an empowering educational finding for practice nurses to share with patients: genetic predisposition is not destiny; consistent exercise significantly mitigates hereditary risk.
""")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────
# EDA 5: METABOLIC TRIAD & RENAL BIOMARKERS (GLUCOSE, CHOLESTEROL, CREATININE)
# ──────────────────────────────────────────────────────────────────────
st.subheader("EDA 5: Metabolic Syndrome & Renal Strain (Biochemical Clustering)")

st.markdown("""
**Why this analysis:**
Hypertension frequently clusters with other features of the metabolic syndrome (dyslipidemia, impaired glucose 
tolerance) and early renal dysfunction. In primary care blood panels, **Fasting Glucose**, **Cholesterol**, 
and **Serum Creatinine** serve as objective laboratory indicators of systemic cardiometabolic stress.
""")

col_eda5_a, col_eda5_b = st.columns(2)

with col_eda5_a:
    fig5a = px.scatter(
        filtered_df,
        x="Fasting_Glucose_mg_dL",
        y="Cholesterol_mg_dL",
        color="Hypertension",
        opacity=0.6,
        color_discrete_map={"No": "#27ae60", "Yes": "#e74c3c"},
        labels={"Fasting_Glucose_mg_dL": "Fasting Glucose (mg/dL)", "Cholesterol_mg_dL": "Total Cholesterol (mg/dL)"},
        title="Fasting Glucose vs Total Cholesterol by Hypertension Status"
    )
    # Add standard clinical threshold lines
    fig5a.add_vline(x=100, line_dash="dash", line_color="gray", annotation_text="Impaired Fasting Glucose (100 mg/dL)")
    fig5a.add_hline(y=200, line_dash="dash", line_color="gray", annotation_text="Borderline High Cholesterol (200 mg/dL)")
    st.plotly_chart(fig5a, use_container_width=True)

with col_eda5_b:
    fig5b = px.box(
        filtered_df,
        x="Hypertension",
        y="Creatinine_mg_dL",
        color="Hypertension",
        color_discrete_map={"No": "#27ae60", "Yes": "#e74c3c"},
        labels={"Creatinine_mg_dL": "Serum Creatinine (mg/dL)"},
        title="Serum Creatinine Distribution by Hypertension Status"
    )
    st.plotly_chart(fig5b, use_container_width=True)

st.info("""
**What we found & Clinical Meaning:**
- Hypertensive patients cluster predominantly in the upper-right quadrant of the metabolic scatter plot (elevated fasting glucose >100 mg/dL and cholesterol >200 mg/dL).
- Serum creatinine levels are slightly elevated in hypertensive patients, reflecting mild microvascular pressure on renal filtration.
- **Decision-Support Takeaway:** Diagnosing hypertension should immediately prompt clinical review of glycemic and lipid panels, as co-occurring metabolic syndrome exponentially accelerates cardiovascular morbidity.
""")

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: KEY FINDINGS & CLINICAL DECISION-SUPPORT TAKEAWAYS
# ══════════════════════════════════════════════════════════════════════
st.header("3. Clinical Takeaways & Project Conclusions")

st.markdown("""
### Summary of 5 Primary Clinical Insights:
1. **Vascular Aging is Measurable Early:** Pulse pressure widening (`Systolic - Diastolic`) begins in middle age and serves as an accessible clinical marker of arterial stiffening before severe hypertension manifests.
2. **Central Fat Surpasses BMI:** Waist circumference adjusted for gender thresholds (NICE guidelines) is a sharper discriminator of hypertension risk than BMI alone.
3. **Synergistic Lifestyle Risks:** High sodium intake and sedentary habits compound each other; interventions addressing both factors produce the strongest preventive outcomes.
4. **Exercise Buffers Hereditary Risk:** An active lifestyle offsets a substantial portion of hereditary hypertension risk, providing strong motivational evidence for patient consultations.
5. **Cardiometabolic Clustering:** Elevated blood pressure rarely occurs alone; elevated fasting glucose and cholesterol indicate underlying systemic metabolic syndrome requiring integrated management.

---

### Application Limitations & Clinical Governance:
- **Observational Cross-Sectional Data:** The dataset captures a snapshot in time; it demonstrates associations but cannot prove direct causality.
- **Non-Diagnostic Scope:** This application is strictly an **educational and decision-support exploration tool** for primary care staff. It must not be used for automated individual diagnosis.
- **Omitted Variables:** Real-world primary care practice would benefit from additional clinical variables, such as current anti-hypertensive medication history, renal eGFR, and diet diary records.
""")
