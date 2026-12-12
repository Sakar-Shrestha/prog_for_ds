import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Hypertension Risk Analysis", layout="wide")

HTN_COLORS = {"No": "#4c78a8", "Yes": "#c8553d"}
GENDER_COLORS = {"Female": "#9d6b94", "Male": "#4d9078"}
ACTIVITY_COLORS = {
    "Sedentary": "#c8553d",
    "Light": "#e39a3b",
    "Moderate": "#4c78a8",
    "Active": "#2e8b57",
}
SMOKING_COLORS = {"Never": "#4c78a8", "Former": "#e39a3b", "Current": "#c8553d"}
STAGE_COLORS = {
    "Normal": "#4c78a8",
    "Elevated": "#e3a33b",
    "Stage 1 Hypertension": "#d9774b",
    "Stage 2 Hypertension": "#a8322d",
}

CATEGORY_ORDER = {
    "Gender": ["Female", "Male"],
    "Age_Group": ["Under 35", "35-49", "50-64", "65+"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High", "Not Reported"],
    "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],
    "Alcohol_Consumption": ["None / Not Recorded", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High", "Not Reported"],
    "Sleep_Category": ["<6 h", "6-6.9 h", "7-9 h", ">9 h", "Not Recorded"],
    "Family_History_HTN": ["No", "Yes"],
    "BMI_Category": ["Underweight", "Normal", "Overweight", "Obese"],
    "Waist_Risk": ["Normal", "Increased Risk", "High Risk", "Not Measured"],
    "Lifestyle_Risk_Group": ["0", "1", "2", "3", "4+"],
    "BP_Category": ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"],
}

LIFESTYLE_RISK_FACTORS = [
    "High / very high sodium intake",
    "Physical inactivity",
    "Moderate / heavy alcohol use",
    "Current smoking",
    "High / very high stress",
    "Short sleep duration (<6 h)",
]

FACTOR_MAP = {
    "Sodium intake": ("Salt_Intake", None, "Strongest modifiable lifestyle association: 18% (Low) to 54% (Very High)."),
    "Physical activity": ("Physical_Activity", None, "49% (Sedentary) down to 19% (Active), with Light closer to Sedentary (38%)."),
    "Alcohol": ("Alcohol_Consumption", None, "29% (None / Not Recorded) up to 50% (Heavy)."),
    "Smoking status": ("Smoking_Status", None, "Former looks highest overall due to older age; check age split below."),
    "Stress level": ("Stress_Level", None, "Gradual rise from 30% (Low) to 44% (Very High)."),
    "Sleep band": ("Sleep_Category", "Sleep_Hours", "Under 6 hours has higher high BP (43%), partly linked to age and stress."),
    "Age group": ("Age_Group", "Age", "Strongest overall driver: 14% under 35 up to 60% at 65+."),
    "Gender": ("Gender", None, "Men 43% vs women 27% overall."),
    "Family history": ("Family_History_HTN", None, "44% with family history vs 30% without."),
    "Weight (BMI band)": ("BMI_Category", "BMI", "Rises from 21% (Normal) to 48% (Obese). Underweight has only n=40."),
    "Waist risk (UK guide)": ("Waist_Risk", "Waist_Circumference_cm", "3-tier waist size bands by gender."),
    "Lifestyle risk count": ("Lifestyle_Risk_Group", None, "Count of 6 lifestyle risk factors: climbs from 14% (0 risks) to 60% (4+)."),
}

SPLIT_OPTIONS = {
    "Gender": "Gender",
    "Age group": "Age_Group",
    "Family history": "Family_History_HTN",
    "BMI category": "BMI_Category",
    "Lifestyle risk count": "Lifestyle_Risk_Group",
}

FINDING_CHAPTERS = [
    "1. BP & Aging",
    "2. Smoking & Age Confounding",
    "3. Physical Activity & Missing Alcohol Data",
    "4. Does Physical Activity Offset Risk Factors?",
    "5. Cumulative Risk Factors & Sodium",
    # "6. Blood Tests & Missing Labs",
]


@st.cache_data
def load_clean_data():
    return pd.read_csv("hypertension_cleaned.csv")


def show_chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def add_extra_flags(df):
    """Add helper columns for the physical activity protective-effect analysis."""
    out = df.copy()
    out["Active_Tier"] = np.where(
        out["Physical_Activity"].isin(["Moderate", "Active"]),
        "Moderate / Active",
        "Sedentary / Light",
    )
    out["Other_Risk_Factors"] = (
        out["Salt_Intake"].isin(["High", "Very High"]).astype(int)
        + out["Alcohol_Consumption"].isin(["Moderate", "Heavy"]).astype(int)
        + (out["Smoking_Status"] == "Current").astype(int)
        + (out["Sleep_Hours"] < 6.0).fillna(False).astype(int)
        + out["Stress_Level"].isin(["High", "Very High"]).astype(int)
    )
    return out


def rate_table(df, col):
    """Calculate group size, cases, and high BP rate."""
    rows = []
    for val, grp in df.groupby(col, observed=False):
        n = int(len(grp))
        if n > 0:
            cases = int(grp["HTN_Binary"].sum())
            rows.append({
                "Group": str(val),
                "People": n,
                "Cases": cases,
                "Rate": cases / n,
            })
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    if col in CATEGORY_ORDER:
        order = [v for v in CATEGORY_ORDER[col] if v in t["Group"].values]
        t["Group"] = pd.Categorical(t["Group"], categories=order, ordered=True)
        t = t.sort_values("Group")
    return t


def ordered_group_rates(df, x_col, color_col):
    """Group high BP rates and sort in exact display order for line charts."""
    out = df.groupby([x_col, color_col], observed=False)["HTN_Binary"].agg(People="count", Rate="mean").reset_index()
    if x_col in CATEGORY_ORDER:
        order = [v for v in CATEGORY_ORDER[x_col] if v in out[x_col].astype(str).values]
        out[x_col] = pd.Categorical(out[x_col].astype(str), categories=order, ordered=True)
    if color_col in CATEGORY_ORDER:
        c_order = [v for v in CATEGORY_ORDER[color_col] if v in out[color_col].astype(str).values]
        out[color_col] = pd.Categorical(out[color_col].astype(str), categories=c_order, ordered=True)
    return out.sort_values([color_col, x_col])


def make_dumbbell_fig(rows, y_col, low_col, high_col, low_label, high_label,
                      low_color, high_color, title, x_title="High BP rate",
                      x_format=".0%", x_range=None, height=390):
    """Build a reusable horizontal dumbbell chart comparing two values."""
    fig = go.Figure()
    for _, r in rows.iterrows():
        fig.add_shape(
            type="line",
            x0=r[low_col],
            y0=r[y_col],
            x1=r[high_col],
            y1=r[y_col],
            line=dict(color="#b8c0cc", width=3),
        )
    low_pos = ["middle left" if a <= b else "middle right" for a, b in zip(rows[low_col], rows[high_col])]
    high_pos = ["middle right" if a <= b else "middle left" for a, b in zip(rows[low_col], rows[high_col])]
    fig.add_trace(go.Scatter(
        x=rows[low_col],
        y=rows[y_col],
        mode="markers+text",
        name=low_label,
        marker=dict(color=low_color, size=11),
        text=rows.get("low_text", ""),
        textposition=low_pos,
        hovertemplate="%{y}<br>" + low_label + ": %{x}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=rows[high_col],
        y=rows[y_col],
        mode="markers+text",
        name=high_label,
        marker=dict(color=high_color, size=11),
        text=rows.get("high_text", ""),
        textposition=high_pos,
        hovertemplate="%{y}<br>" + high_label + ": %{x}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(t=45, b=20, l=10, r=20),
        xaxis_title=x_title,
        xaxis_tickformat=x_format,
        yaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if x_range:
        fig.update_xaxes(range=x_range)
    return fig


def show_finding_box(why_text, what_text, takeaway_text, caveat_text=""):
    """Render clear Why, What, and Takeaway boxes for each finding."""
    st.info(f"**Why I checked:** {why_text}")
    c1, c2 = st.columns(2)
    with c1:
        st.success(f"**What the data shows:** {what_text}")
    with c2:
        msg = f"**Key takeaway:** {takeaway_text}"
        if caveat_text:
            msg += f"\n\n*Keep in mind:* {caveat_text}"
        st.warning(msg)


def sidebar_filters(df):
    st.sidebar.header("Filter People")
    st.sidebar.caption("Filters apply to Tab 3 (Interactive Explorer). Tabs 1 and 2 show all 5,000 people.")

    min_age = int(df["Age"].min())
    max_age = int(df["Age"].max()) + 1
    age_range = st.sidebar.slider("Age range", min_age, max_age, (min_age, max_age))
    sexes = st.sidebar.multiselect("Gender", CATEGORY_ORDER["Gender"], default=CATEGORY_ORDER["Gender"])
    fam = st.sidebar.multiselect("Family history of high BP", CATEGORY_ORDER["Family_History_HTN"], default=CATEGORY_ORDER["Family_History_HTN"])
    bmi = st.sidebar.multiselect("Weight (BMI band)", CATEGORY_ORDER["BMI_Category"], default=CATEGORY_ORDER["BMI_Category"])

    mask = (
        df["Age"].between(age_range[0], age_range[1])
        & df["Gender"].isin(sexes)
        & df["Family_History_HTN"].isin(fam)
        & df["BMI_Category"].isin(bmi)
    )
    selected = df[mask]

    st.sidebar.metric("People selected", f"{len(selected):,}", f"{len(selected)/len(df):.0%} of dataset", delta_color="off")
    if len(selected) > 0:
        st.sidebar.metric("High BP rate (130/80)", f"{selected['HTN_Binary'].mean():.1%}")
    return selected


# ---------------------------------------------------------
# TAB 1: OVERALL SNAPSHOT
# ---------------------------------------------------------
def show_overall_snapshot(df):
    st.header("1. Data Overview")
    st.caption(
        "Before looking for risk drivers, I check all 5,000 records, see how high blood pressure is defined, "
        "and compare which factors create the biggest gaps."
    )

    n = len(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total People", f"{n:,}")
    c2.metric("High BP (US 130/80)", f"{df['HTN_Binary'].mean():.1%}", "1,750 people", delta_color="off")
    c3.metric("High BP (UK 140/90)", f"{(df['UK_NICE_HTN'] == 'Yes').mean():.1%}", "603 people", delta_color="off")
    c4.metric("Median Age", f"{df['Age'].median():.0f} yrs")
    c5.metric("Family History(Yes)", f"{(df['Family_History_HTN'] == 'Yes').mean():.0%}")

    left, right = st.columns(2)
    with left:
        st.subheader("US 130/80 vs UK 140/90 Cut-offs")
        fig_bp = px.scatter(
            df,
            x="Systolic_BP_mmHg",
            y="Diastolic_BP_mmHg",
            color="BP_Category",
            category_orders={"BP_Category": CATEGORY_ORDER["BP_Category"]},
            color_discrete_map=STAGE_COLORS,
            opacity=0.45,
            labels={"Systolic_BP_mmHg": "Systolic (mmHg)", "Diastolic_BP_mmHg": "Diastolic (mmHg)", "BP_Category": "Stage"},
            title="Blood Pressure Readings(n = 5000)",
        )
        fig_bp.add_vline(x=130, line_dash="dot", line_color="#d9774b", annotation_text="US 130")
        fig_bp.add_hline(y=80, line_dash="dot", line_color="#d9774b", annotation_text="US 80")
        fig_bp.add_vline(x=140, line_dash="dash", line_color="#a8322d", annotation_text="UK 140")
        fig_bp.add_hline(y=90, line_dash="dash", line_color="#a8322d", annotation_text="UK 90")
        fig_bp.update_layout(height=410, margin=dict(t=45, b=10), legend=dict(orientation="h", y=-0.2))
        show_chart(fig_bp)

    with right:
        st.subheader("Which factor is most strongly associated with hypertension?")
        comparisons = [
            ("Age (Under 35 vs 65+)", "Age_Group", "Under 35", "65+"),
            ("Sodium intake (Low vs Very High)", "Salt_Intake", "Low", "Very High"),
            ("Physical activity (Active vs Sedentary)", "Physical_Activity", "Active", "Sedentary"),
            ("BMI (Normal vs Obese)", "BMI_Category", "Normal", "Obese"),
            ("Waist (Normal vs High Risk)", "Waist_Risk", "Normal", "High Risk"),
            ("Alcohol (None/Unrec vs Heavy)", "Alcohol_Consumption", "None / Not Recorded", "Heavy"),
            ("Gender (Female vs Male)", "Gender", "Female", "Male"),
            ("Family History (No vs Yes)", "Family_History_HTN", "No", "Yes"),
            ("Stress (Low vs Very High)", "Stress_Level", "Low", "Very High"),
            ("Sleep (7-9 h vs <6 h)", "Sleep_Category", "7-9 h", "<6 h"),
            ("Smoking (Never vs Current)", "Smoking_Status", "Never", "Current"),
        ]
        gap_rows = []
        for label, col, lo_v, hi_v in comparisons:
            r_lo = df.loc[df[col] == lo_v, "HTN_Binary"].mean()
            r_hi = df.loc[df[col] == hi_v, "HTN_Binary"].mean()
            gap_rows.append({
                "Factor": label,
                "Low_Rate": r_lo,
                "High_Rate": r_hi,
                "Gap": r_hi - r_lo,
                "low_text": f"{r_lo:.0%}",
                "high_text": f"{r_hi:.0%}",
            })
        gap_df = pd.DataFrame(gap_rows).sort_values("Gap", ascending=True)
        fig_gap = make_dumbbell_fig(
            gap_df,
            y_col="Factor",
            low_col="Low_Rate",
            high_col="High_Rate",
            low_label="Lowest-risk group",
            high_label="Highest-risk group",
            low_color="#4c78a8",
            high_color="#c8553d",
            title="High BP Rate Gap Across Key Factors",
            x_range=[0.05, 0.72],
            height=410,
        )
        show_chart(fig_gap)
        st.caption(
            "Age, sodium intake, physical activity, and weight show the widest gaps. "
            "Smoking looks strangely small (+5 pts), which leads directly to Finding 2."
        )

    st.subheader("Age & Gender Balance")
    ages = df.groupby(["Age_Group", "Gender"], observed=False).size().reset_index(name="People")
    fig_age = px.bar(
        ages,
        x="Age_Group",
        y="People",
        color="Gender",
        barmode="group",
        text="People",
        category_orders={"Age_Group": CATEGORY_ORDER["Age_Group"]},
        color_discrete_map=GENDER_COLORS,
    )
    fig_age.update_layout(height=270, margin=dict(t=10, b=10), xaxis_title="Age group", legend_title="")
    show_chart(fig_age)

    with st.expander("How I cleaned the data and handled blanks"):
        st.markdown("""
        - **Alcohol (27.4% blank):** Even though blank rows have a lower high BP rate (29.3%) than Occasional (32.4%). I label them `"None / Not Recorded"` instead of guessing.
        - **Sodium intake (1.2%) and Stress (1.8%):** Self-reported blanks are labeled `"Not Reported"`.
        - **Blood tests and Waist:** Left blank (`NaN`) so I never invent test results. Missing flags are saved because people missing blood tests tend to be younger.
        - **Original units kept:** Measurements like `mmHg`, `mg/dL`, and `cm` are kept in plain numbers.
        - **References**
        - British Heart Foundation (BHF) (2024) *High blood pressure (hypertension)*. Available at: https://www.bhf.org.uk/ (Accessed: November 2026).
        - National Institute for Health and Care Excellence (NICE) (2023) *Hypertension in adults: diagnosis and management (NG136)*. Available at: https://www.nice.org.uk/guidance/ng136 (Accessed: November 2026).
        - NHS England (2023) *Health Survey for England: Hypertension prevalence and management*. Available at: https://www.england.nhs.uk/ (Accessed: November 2026).
        """
                    )


# ---------------------------------------------------------
# TAB 2: EDAs
# ---------------------------------------------------------
def render_finding_1(df):
    st.subheader("EDA 1: How High Blood Pressure Changes With Age")
    normo = df[df["Hypertension"] == "No"]
    r_pp = normo["Age"].corr(normo["Pulse_Pressure"])

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.violin(
            normo,
            x="Age_Group",
            y="Pulse_Pressure",
            box=True,
            points=False,
            category_orders={"Age_Group": CATEGORY_ORDER["Age_Group"]},
            color_discrete_sequence=["#4c78a8"],
            labels={"Pulse_Pressure": "Gap between top & bottom BP (mmHg)", "Age_Group": "Age group"},
            title=f"BP Gap (Pulse Pressure) in Normal-BP Adults (n = {len(normo):,})",
        )
        fig1.update_layout(height=360, margin=dict(t=45, b=10))
        show_chart(fig1)

    with c2:
        htn = df[df["Hypertension"] == "Yes"].copy()
        sys_hi = htn["Systolic_BP_mmHg"] >= 130
        dia_hi = htn["Diastolic_BP_mmHg"] >= 80
        htn["Pattern"] = np.select(
            [sys_hi & ~dia_hi, ~sys_hi & dia_hi],
            ["Top only (>=130)", "Bottom only (>=80)"],
            default="Both raised",
        )
        mix = (
            pd.crosstab(htn["Age_Group"], htn["Pattern"], normalize="index")
            .reindex(CATEGORY_ORDER["Age_Group"])
            .reset_index()
            .melt(id_vars="Age_Group", var_name="Pattern", value_name="Share")
        )
        fig2 = px.bar(
            mix,
            y="Age_Group",
            x="Share",
            color="Pattern",
            orientation="h",
            text=mix["Share"].map("{:.0%}".format),
            category_orders={
                "Age_Group": CATEGORY_ORDER["Age_Group"],
                "Pattern": ["Bottom only (>=80)", "Both raised", "Top only (>=130)"],
            },
            color_discrete_map={
                "Bottom only (>=80)": "#4c78a8",
                "Both raised": "#d9774b",
                "Top only (>=130)": "#9d6b94",
            },
            title=f"Which BP Number Is Raised in High-BP People (n = {len(htn):,})",
        )
        fig2.update_layout(height=360, margin=dict(t=45, b=10), xaxis_tickformat=".0%", xaxis_title="Share of high-BP group", yaxis_title="", legend=dict(orientation="h", y=-0.22))
        show_chart(fig2)

    show_finding_box(
        why_text="Age showed the widest gap (+46 pts). I wanted to know if blood pressure shifts quietly with age even in normal-BP people, and whether young vs old adults fail different BP numbers.",
        what_text=f"Even with normal BP, the median gap between top and bottom readings (Pulse Pressure) climbs from 35 mmHg under 35 to 46 mmHg at 65+. Among people with high BP, most of under-35s only have a raised diastolic number (>= 80), while most of 65+ adults have a raised systolic number (>= 130).",
        takeaway_text="In younger adults, looking only at the top BP number I miss the majority of high BP cases. Similarly in older adults, looking only at the bottom number I miss most cases.",

    )


def render_finding_2(df):
    st.subheader("EDA 2: Why Former Smokers Appear to Have Higher Risk Than Current Smokers (Confounding by Age)")
    smoke_age_avg = df.groupby("Smoking_Status")["Age"].mean()

    c1, c2 = st.columns(2)
    with c1:
        sa = ordered_group_rates(df, "Age_Group", "Smoking_Status")
        fig1 = px.line(
            sa,
            x="Age_Group",
            y="Rate",
            color="Smoking_Status",
            markers=True,
            category_orders={"Age_Group": CATEGORY_ORDER["Age_Group"], "Smoking_Status": ["Never", "Former", "Current"]},
            color_discrete_map=SMOKING_COLORS,
            labels={"Rate": "High BP rate", "Age_Group": "Age group", "Smoking_Status": "Smoking"},
            title="Smoking vs High BP Within Each Age Group",
        )
        fig1.update_traces(line=dict(width=3), marker=dict(size=9))
        fig1.update_layout(
            height=360,
            margin=dict(t=45, b=10),
            yaxis_tickformat=".0%",
            yaxis_range=[0, 0.72],
            legend=dict(orientation="h", y=-0.22),
        )
        fig1.add_annotation(
            x="Under 35",
            y=0.58,
            showarrow=False,
            align="left",
            bgcolor="#0E0D0D",
            bordercolor="#cccccc",
            text=f"Average age:<br>Former: {smoke_age_avg['Former']:.1f} yrs<br>Current: {smoke_age_avg['Current']:.1f} yrs",
        )
        show_chart(fig1)

    with c2:
        ga = ordered_group_rates(df, "Age_Group", "Gender")
        fig2 = px.line(
            ga,
            x="Age_Group",
            y="Rate",
            color="Gender",
            markers=True,
            category_orders={"Age_Group": CATEGORY_ORDER["Age_Group"], "Gender": ["Female", "Male"]},
            color_discrete_map=GENDER_COLORS,
            labels={"Rate": "High BP rate", "Age_Group": "Age group"},
            title="Men vs Women Across Age Groups",
        )
        fig2.update_traces(line=dict(width=3), marker=dict(size=9))
        fig2.update_layout(height=360, margin=dict(t=45, b=10), yaxis_tickformat=".0%", yaxis_range=[0, 0.75], legend=dict(orientation="h", y=-0.22))
        show_chart(fig2)

    show_finding_box(
        why_text="In overall numbers, Former smokers look worst (42.5% vs 35.5% for Current smokers). I checked whether quitting raises BP or whether age is distorting the comparison.",
        what_text="Former smokers average 55.9 years old compared with 44.6 years for Current smokers (+11.3 years older). Inside young and middle-aged groups, Current smokers actually have the highest rates. Men stay higher than women at every age, though women rise sharply after age 50 (from 18.2% to 54.7% at 65+).",
        takeaway_text="Never trust overall averages when one group is much older. Splitting by age reveals smoking's true risk in younger adults and shows the narrowing gender gap after 50.",
        caveat_text="The dataset does not record how heavily people smoked or how long ago former smokers quit.",
    )


def render_finding_3(df):
    st.subheader("EDA 3: Does Light Physical Activity Reduce Risk, and What Do Missing Alcohol Data Indicate?")
    c1, c2 = st.columns(2)
    with c1:
        aa = ordered_group_rates(df, "Age_Group", "Physical_Activity")
        fig1 = px.line(
            aa,
            x="Age_Group",
            y="Rate",
            color="Physical_Activity",
            markers=True,
            category_orders={"Age_Group": CATEGORY_ORDER["Age_Group"], "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"]},
            color_discrete_map=ACTIVITY_COLORS,
            labels={"Rate": "High BP rate", "Age_Group": "Age group", "Physical_Activity": "Activity"},
            title="Activity Tiers Across Age: Light Sits Close to Sedentary",
        )
        fig1.update_traces(line=dict(width=3), marker=dict(size=9))
        fig1.update_layout(height=360, margin=dict(t=45, b=10), yaxis_tickformat=".0%", yaxis_range=[0, 0.80], legend=dict(orientation="h", y=-0.22))
        show_chart(fig1)

    with c2:
        alc = rate_table(df, "Alcohol_Consumption")
        fig2 = go.Figure()
        for _, r in alc.iterrows():
            fig2.add_shape(type="line", x0=0, y0=r["Group"], x1=r["Rate"], y1=r["Group"], line=dict(color="#c7ced8", width=4))
        fig2.add_trace(go.Scatter(
            x=alc["Rate"],
            y=alc["Group"],
            mode="markers+text",
            marker=dict(color="#c8553d", size=12),
            text=[f"{r:.1%} (n={n:,})" for r, n in zip(alc["Rate"], alc["People"])],
            textposition="top center",
            hovertemplate="%{y}<br>Rate: %{x:.1%}<extra></extra>",
        ))
        fig2.update_layout(
            title="Alcohol Gradient: Blank Entries Sit at the Bottom",
            height=360,
            margin=dict(t=45, b=20, l=10, r=20),
            xaxis_title="High BP rate",
            xaxis_tickformat=".0%",
            xaxis_range=[0, 0.62],
            yaxis_title="",
        )
        show_chart(fig2)

    show_finding_box(
        why_text="Two patterns stood out in our charts: Light activity had surprisingly high BP rates (38.1%), and 27.4% of rows left Alcohol blank with no 'None' option in the raw survey.",
        what_text="At every age, Light activity stays high (50-64 yrs: 46.9% vs Moderate 32.6%), forming a clear split between Sedentary/Light and Moderate/Active. For Alcohol, the 1,368 blank rows have the lowest rate (29.3%), sitting below Occasional (32.4%), Moderate (39.6%), and Heavy (49.5%).",
        takeaway_text="Casual light movement does not match the drop seen with moderate exercise. Also, blank alcohol rows behave like non-drinkers, confirming why I labeled them 'None / Not Recorded' instead of guessing Occasional.",
        caveat_text="Self-reported habits can under-report drinking, and blank answers remain unconfirmed.",
    )


def render_finding_4(df):
    st.subheader("EDA 4: Can Regular Physical Activity Offset Lifestyle Risk Factors and Family History?")
    ext = add_extra_flags(df)

    combos = [
        ("No additional risk factors", (ext["Family_History_HTN"] == "No") & (ext["Other_Risk_Factors"] == 0)),
        ("Current smoker", ext["Smoking_Status"] == "Current"),
        ("Short sleep duration (<6 h)", (ext["Sleep_Hours"] < 6.0).fillna(False)),
        ("Moderate / heavy alcohol use", ext["Alcohol_Consumption"].isin(["Moderate", "Heavy"])),
        ("High / very high sodium intake", ext["Salt_Intake"].isin(["High", "Very High"])),
        ("Family history (Yes)", ext["Family_History_HTN"] == "Yes"),
        ("2+ other lifestyle risk factors", ext["Other_Risk_Factors"] >= 2),
        ("Family history + 2+ lifestyle risk factors", (ext["Family_History_HTN"] == "Yes") & (ext["Other_Risk_Factors"] >= 2)),
    ]

    shield_rows = []
    for label, mask in combos:
        sub = ext[mask]
        r_good = sub.loc[sub["Active_Tier"] == "Moderate / Active", "HTN_Binary"].mean()
        r_low = sub.loc[sub["Active_Tier"] == "Sedentary / Light", "HTN_Binary"].mean()
        shield_rows.append({
            "Profile": label,
            "Good_Rate": r_good,
            "Low_Rate": r_low,
            "low_text": f"{r_good:.0%}",
            "high_text": f"{r_low:.0%}",
        })
    shield_df = pd.DataFrame(shield_rows[::-1])

    c1, c2 = st.columns(2)
    with c1:
        fig1 = make_dumbbell_fig(
            shield_df,
            y_col="Profile",
            low_col="Good_Rate",
            high_col="Low_Rate",
            low_label="Moderate / Active",
            high_label="Sedentary / Light",
            low_color="#2e8b57",
            high_color="#c8553d",
            title="Physical Activity Across High-Risk Profiles",
            x_range=[0, 0.76],
            height=410,
        )
        show_chart(fig1)

    with c2:
        ext["Age_Band"] = np.where(ext["Age"] >= 50, "Age 50+", "Under 50")
        ext["Cohort"] = ext["Age_Band"] + " | Fam Hx: " + ext["Family_History_HTN"]
        cohort_order = [
            "Under 50 | Fam Hx: No",
            "Under 50 | Fam Hx: Yes",
            "Age 50+ | Fam Hx: No",
            "Age 50+ | Fam Hx: Yes",
        ]
        rows = []
        for coh in cohort_order:
            for tier in ["Sedentary / Light", "Moderate / Active"]:
                sub = ext[(ext["Cohort"] == coh) & (ext["Active_Tier"] == tier)]
                rows.append({
                    "Cohort": coh,
                    "Activity": tier,
                    "Rate": sub["HTN_Binary"].mean(),
                    "People": len(sub),
                })
        cdf = pd.DataFrame(rows)
        fig2 = px.bar(
            cdf,
            x="Cohort",
            y="Rate",
            color="Activity",
            barmode="group",
            text=cdf["Rate"].map("{:.0%}".format),
            category_orders={"Cohort": cohort_order, "Activity": ["Sedentary / Light", "Moderate / Active"]},
            color_discrete_map={"Sedentary / Light": "#c8553d", "Moderate / Active": "#2e8b57"},
            hover_data={"People": ":,", "Rate": ":.1%"},
            title="Is the Protective Association of Physical Activity Maintained After Age 50 & With Family History?",
        )
        fig2.update_layout(height=410, margin=dict(t=45, b=10), xaxis_title="", yaxis_title="High BP rate", yaxis_tickformat=".0%", yaxis_range=[0, 0.80], legend=dict(orientation="h", y=-0.22))
        show_chart(fig2)

    show_finding_box(
        why_text="I examined whether regular physical activity offsets the elevated risk associated with smoking, short sleep duration, alcohol use, high sodium intake, or family history. I tested individual and combined risk factors, then stratified by age 50+ to check that age was not confounding the result.",
        what_text="Moderate or Active physical activity is associated with a 19 to 27 percentage-point lower hypertension rate across every high-risk group: current smokers drop from 43% to 25%, short sleepers from 52% to 30%, moderate/heavy drinkers from 52% to 29%, and family history + 2+ lifestyle risk factors from 66% to 38%. Even at age 50+ with family history, rates fall from 68% to 44% (34% for the Active group alone).",
        takeaway_text="Physical activity shows a strong protective association, bringing most single-risk groups down to 25% to 32%. However, it attenuates rather than eliminates risk when several factors coexist: active people with family history + 2+ lifestyle risk factors (38%) remain well above active people with no additional risk factors (5%).",
        caveat_text="Physical activity does not guarantee normal blood pressure, and people with multiple risk factors remain at elevated risk of hypertension.",
    )


def render_finding_5(df):
    st.subheader("EDA 5: How Cumulative Lifestyle Risk Factors and Sodium Intake Compound Hypertension Risk")

    # Legend so the numbers on the heatmap's x-axis are understood
    factor_list = "".join(f"\n{i}. {f}" for i, f in enumerate(LIFESTYLE_RISK_FACTORS, start=1))
    st.info(
        "**How to read the heatmap:** The number on the x-axis is each person's count of lifestyle risk factors "
        "(0 to 6). One point is added for each of the following that applies to them:"
        f"{factor_list}"
        "\n\nFor example, **0** means none of these apply, and **4+** means four or more apply together."
    )

    c1, c2 = st.columns(2)
    with c1:
        g = df.groupby(["Age_Group", "Lifestyle_Risk_Group"], observed=False)["HTN_Binary"].agg(["mean", "size"]).reset_index()
        rate = g.pivot(index="Age_Group", columns="Lifestyle_Risk_Group", values="mean").reindex(
            index=CATEGORY_ORDER["Age_Group"], columns=CATEGORY_ORDER["Lifestyle_Risk_Group"]
        )
        size = g.pivot(index="Age_Group", columns="Lifestyle_Risk_Group", values="size").reindex(
            index=CATEGORY_ORDER["Age_Group"], columns=CATEGORY_ORDER["Lifestyle_Risk_Group"]
        )
        text = rate.map(lambda v: "" if pd.isna(v) else f"{v:.0%}") + size.map(lambda v: "" if pd.isna(v) else f"<br>n={int(v)}")

        fig1 = px.imshow(
            rate.values,
            x=[str(c) for c in rate.columns],
            y=[str(i) for i in rate.index],
            color_continuous_scale="Reds",
            zmin=0,
            zmax=0.9,
            aspect="auto",
            labels=dict(x="Number of lifestyle risk factors (out of 6)", y="Age group", color="High BP rate"),
            title="Age × Number of Lifestyle Risk Factors",
        )
        fig1.update_traces(text=text.values, texttemplate="%{text}")
        fig1.update_xaxes(type="category")
        fig1.update_yaxes(type="category")
        fig1.update_layout(height=370, margin=dict(t=45, b=10), coloraxis_colorbar_tickformat=".0%")
        show_chart(fig1)

    with c2:
        clean_salt = df[df["Salt_Intake"] != "Not Reported"]
        rows = []
        for fam in ["No", "Yes"]:
            for salt in ["Low", "Normal", "High", "Very High"]:
                sub = clean_salt[(clean_salt["Family_History_HTN"] == fam) & (clean_salt["Salt_Intake"] == salt)]
                rows.append({
                    "Family_History_HTN": fam,
                    "Salt_Intake": salt,
                    "Rate": sub["HTN_Binary"].mean(),
                    "People": len(sub),
                })
        sf = pd.DataFrame(rows)
        fig2 = px.line(
            sf,
            x="Salt_Intake",
            y="Rate",
            color="Family_History_HTN",
            markers=True,
            category_orders={"Salt_Intake": ["Low", "Normal", "High", "Very High"]},
            color_discrete_map=HTN_COLORS,
            hover_data={"People": ":,", "Rate": ":.1%"},
            labels={"Rate": "High BP rate", "Salt_Intake": "Sodium intake", "Family_History_HTN": "Family history"},
            title="Sodium Intake vs High BP by Family History",
        )
        fig2.update_traces(line=dict(width=3), marker=dict(size=9))
        fig2.update_layout(height=370, margin=dict(t=45, b=10), yaxis_tickformat=".0%", yaxis_range=[0, 0.72], legend=dict(orientation="h", y=-0.22))
        show_chart(fig2)

    show_finding_box(
        why_text="Beyond physical activity alone, I examined the combined effect of lifestyle risk factors (high sodium intake, physical inactivity, moderate/heavy alcohol use, current smoking, high stress, <6 h sleep) on hypertension rates across age and family history.",
        what_text="Under 35, the hypertension rate rises over 9x from 3.5% (0 risk factors) to 33.6% (4+), and at 65+ it rises from 26.8% to 84.9%. Sodium intake shows a roughly 3x increase in both family history groups.",
        takeaway_text="Someone with a family history who keeps sodium intake low or normal (21.7% to 36.9%) still has lower high BP than someone with no family history eating very high sodium (46.8%).",

    )


# def render_finding_6(df):
#     st.subheader("EDA 6: Do Blood Tests Tell the Truth? (Missing Labs & Creatinine Trap)")
#     lab_df = df.dropna(subset=["Fasting_Glucose_mg_dL", "Cholesterol_mg_dL", "Creatinine_mg_dL"])

#     c1, c2 = st.columns(2)
#     with c1:
#         miss_rows = []
#         check_cols = [
#             ("Fasting Glucose", "Fasting_Glucose_mg_dL_Missing"),
#             ("Cholesterol", "Cholesterol_mg_dL_Missing"),
#             ("Creatinine", "Creatinine_mg_dL_Missing"),
#             ("Waist Circumference", "Waist_Circumference_cm_Missing"),
#             ("Sleep Hours", "Sleep_Hours_Missing"),
#             ("Salt Intake", "Salt_Intake_Missing"),
#             ("Alcohol Consumption", "Alcohol_Consumption_Missing"),
#             ("Stress Level", "Stress_Level_Missing"),
#         ]
#         for label, flag in check_cols:
#             m = df[flag] == 1
#             miss_rows.append({
#                 "Column": label,
#                 "Age_Missing": df.loc[m, "Age"].mean(),
#                 "Age_Present": df.loc[~m, "Age"].mean(),
#                 "low_text": f"{df.loc[m, 'Age'].mean():.1f}",
#                 "high_text": f"{df.loc[~m, 'Age'].mean():.1f}",
#             })
#         mdf = pd.DataFrame(miss_rows)
#         fig1 = make_dumbbell_fig(
#             mdf,
#             y_col="Column",
#             low_col="Age_Missing",
#             high_col="Age_Present",
#             low_label="Average age when missing",
#             high_label="Average age when recorded",
#             low_color="#e39a3b",
#             high_color="#4c78a8",
#             title="Why Dropping Blank Labs Skews Data Older (452 Rows Dropped)",
#             x_title="Average age (years)",
#             x_format=".0f",
#             x_range=[38, 55],
#             height=380,
#         )
#         show_chart(fig1)

#     with c2:
#         metric_choice = st.radio(
#             "Compare blood test by age (and gender for Creatinine):",
#             ["Creatinine (mg/dL) by Gender & Age", "Blood Sugar / Glucose (mg/dL) by Age"],
#             horizontal=True,
#         )
#         if metric_choice.startswith("Creatinine"):
#             cg = (
#                 lab_df.groupby(["Gender", "Age_Group", "Hypertension"], observed=False)["Creatinine_mg_dL"]
#                 .mean()
#                 .unstack()
#                 .reset_index()
#             )
#             cg["Group"] = cg["Gender"] + " | " + cg["Age_Group"].astype(str)
#             order = [f"{g} | {a}" for g in ["Female", "Male"] for a in CATEGORY_ORDER["Age_Group"]]
#             cg["Group"] = pd.Categorical(cg["Group"], categories=order, ordered=True)
#             cg = cg.sort_values("Group")
#             cg["low_text"] = cg["No"].map("{:.2f}".format)
#             cg["high_text"] = cg["Yes"].map("{:.2f}".format)
#             fig2 = make_dumbbell_fig(
#                 cg,
#                 y_col="Group",
#                 low_col="No",
#                 high_col="Yes",
#                 low_label="No High BP",
#                 high_label="High BP",
#                 low_color="#4c78a8",
#                 high_color="#c8553d",
#                 title=f"Creatinine Gaps Shrink to 0.01-0.04 When Split by Age & Gender (n = {len(lab_df):,})",
#                 x_title="Average Creatinine (mg/dL)",
#                 x_format=".2f",
#                 x_range=[0.70, 1.22],
#                 height=340,
#             )
#             show_chart(fig2)
#         else:
#             gg = (
#                 lab_df.groupby(["Age_Group", "Hypertension"], observed=False)["Fasting_Glucose_mg_dL"]
#                 .mean()
#                 .unstack()
#                 .reindex(CATEGORY_ORDER["Age_Group"])
#                 .reset_index()
#             )
#             gg["low_text"] = gg["No"].map("{:.1f}".format)
#             gg["high_text"] = gg["Yes"].map("{:.1f}".format)
#             fig2 = make_dumbbell_fig(
#                 gg,
#                 y_col="Age_Group",
#                 low_col="No",
#                 high_col="Yes",
#                 low_label="No High BP",
#                 high_label="High BP",
#                 low_color="#4c78a8",
#                 high_color="#c8553d",
#                 title=f"Blood Sugar Stays +4 to +5 mg/dL Higher at Every Age (n = {len(lab_df):,})",
#                 x_title="Average Blood Sugar / Fasting Glucose (mg/dL)",
#                 x_format=".0f",
#                 x_range=[83, 106],
#                 height=340,
#             )
#             show_chart(fig2)

#     show_finding_box(
#         why_text="In raw data, Creatinine (0.91 vs 1.01 mg/dL) and Blood Sugar / Fasting Glucose (90.9 vs 97.8 mg/dL) look higher in people with high BP. We checked if missing labs are biased and whether age and gender explain the differences.",
#         what_text="Dropping rows with any missing lab removes 452 people (9.0%) who are much younger (42.8 vs 49.2 yrs). In the 4,548 complete rows, Blood Sugar stays 4.4 to 5.4 mg/dL higher in people with high BP at every age. By contrast, Creatinine differences shrink from +0.10 mg/dL crudely down to just 0.01 to 0.04 mg/dL once split by Gender and Age.",
#         takeaway_text="Do not assume higher raw creatinine means kidney trouble when men and older adults naturally have higher creatinine and higher BP. Blood sugar keeps a real, modest link across ages.",
#         caveat_text="Some extra blood markers (HDL, triglycerides, eGFR) are not included in this dataset.",
#     )


def show_investigation_story(df):
    st.header("2. Exploratory Data Analysis")
    # st.caption("Toggle for full page.")

    c_nav, c_mode = st.columns([4, 1])
    show_all = c_mode.toggle("Show all on one page", value=False)

    renderers = [
        render_finding_1,
        render_finding_2,
        render_finding_3,
        render_finding_4,
        render_finding_5,
        # render_finding_6,
    ]

    if show_all:
        for i, fn in enumerate(renderers):
            fn(df)
            if i < len(renderers) - 1:
                st.divider()
    else:
        choice = c_nav.radio("Choose story chapter", FINDING_CHAPTERS, horizontal=True, label_visibility="collapsed")
        idx = FINDING_CHAPTERS.index(choice)
        renderers[idx](df)

    st.divider()
    st.subheader("Story Wrap-Up & Key Limitations")
    st.markdown("""
    - **Age and lifestyle factors interact:** Age is the strongest driver, while high sodium intake, physical inactivity, excess weight, and alcohol use compound risk across every age band.
    - **Unadjusted averages can mislead:** Crude smoking rates and raw creatinine levels point to the wrong conclusion until stratified by age and gender.
    - **Physical activity is associated with lower risk:** Moderate to active physical activity is linked to sharply lower hypertension rates, even among current smokers, short sleepers, heavy drinkers, high-sodium consumers, and those with a family history of hypertension. Multiple concurrent risk factors still carry elevated risk.
    - **Limitations:** This is an observational dataset, so the findings show associations rather than causation and cannot establish the primary drivers of hypertension.
    """)


# ---------------------------------------------------------
# TAB 3: INTERACTIVE EXPLORER
# ---------------------------------------------------------
def show_factor_explorer(df):
    st.subheader("1. Single Risk Factor Impact")
    label = st.selectbox("Select risk factor", list(FACTOR_MAP), index=0)
    col, num_col, note = FACTOR_MAP[label]

    t = rate_table(df, col)
    fig = go.Figure()
    for _, r in t.iterrows():
        fig.add_shape(type="line", x0=0, y0=str(r["Group"]), x1=r["Rate"], y1=str(r["Group"]), line=dict(color="#cfd6e0", width=4))
    fig.add_trace(go.Scatter(
        x=t["Rate"],
        y=t["Group"].astype(str),
        mode="markers+text",
        marker=dict(color="#c8553d", size=12),
        text=[f"{r:.0%} (n={n:,})" for r, n in zip(t["Rate"], t["People"])],
        textposition="top center",
        hovertemplate="%{y}<br>Rate: %{x:.1%}<extra></extra>",
    ))
    fig.update_layout(
        height=340,
        margin=dict(t=35, b=15),
        xaxis_title="High BP rate",
        xaxis_tickformat=".0%",
        xaxis_range=[0, min(1.0, max(0.7, t["Rate"].max() + 0.14))],
        yaxis_title="",
    )
    show_chart(fig)

    # Explain what the "Lifestyle risk count" numbers mean when that factor is selected
    if col == "Lifestyle_Risk_Group":
        st.caption(
            "Numbers on the axis are a count of lifestyle risk factors per person: "
            + "; ".join(LIFESTYLE_RISK_FACTORS)
            + "."
        )


def show_exercise_shield_checker(df):
    st.subheader("2. Interactive Check: Does Physical Activity Offset Specific Risk Factors?")
    st.caption("Pick a profile below to compare high BP rates between Sedentary/Light and Moderate/Active people.")

    ext = add_extra_flags(df)
    c1, c2, c3 = st.columns(3)
    age_opt = c1.selectbox("Age band", ["All ages", "Under 50", "50+"], key="sim_age")
    fam_opt = c2.selectbox("Family history", ["Any", "Yes", "No"], key="sim_fam")
    habit_opt = c3.selectbox(
        "Additional risk factor",
        [
            "Any person",
            "Current smoker",
            "Short sleep duration (<6 h)",
            "Moderate / heavy alcohol use",
            "High / very high sodium intake",
            "High / very high stress",
            "2+ other lifestyle risk factors",
        ],
        key="sim_habit",
    )

    mask = pd.Series(True, index=ext.index)
    if age_opt == "Under 50":
        mask &= ext["Age"] < 50
    elif age_opt == "50+":
        mask &= ext["Age"] >= 50

    if fam_opt != "Any":
        mask &= ext["Family_History_HTN"] == fam_opt

    if habit_opt == "Current smoker":
        mask &= ext["Smoking_Status"] == "Current"
    elif habit_opt == "Short sleep duration (<6 h)":
        mask &= (ext["Sleep_Hours"] < 6.0).fillna(False)
    elif habit_opt == "Moderate / heavy alcohol use":
        mask &= ext["Alcohol_Consumption"].isin(["Moderate", "Heavy"])
    elif habit_opt == "High / very high sodium intake":
        mask &= ext["Salt_Intake"].isin(["High", "Very High"])
    elif habit_opt == "High / very high stress":
        mask &= ext["Stress_Level"].isin(["High", "Very High"])
    elif habit_opt == "2+ other lifestyle risk factors":
        mask &= ext["Other_Risk_Factors"] >= 2

    sub = ext[mask]
    rows = []
    for tier in ["Sedentary / Light", "Moderate / Active"]:
        part = sub.loc[sub["Active_Tier"] == tier, "HTN_Binary"]
        rows.append({"Tier": tier, "People": len(part), "Rate": part.mean() if len(part) else np.nan})
    res = pd.DataFrame(rows)

    if (res["People"] == 0).any():
        st.warning("No matching people in one of the physical activity tiers for this exact combination. Widen your selection.")
        return

    r_low = res.loc[res["Tier"] == "Sedentary / Light", "Rate"].iloc[0]
    r_good = res.loc[res["Tier"] == "Moderate / Active", "Rate"].iloc[0]
    diff_pts = (r_good - r_low) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Sedentary / Light", f"{r_low:.1%}", f"n = {int(res.loc[0, 'People']):,}", delta_color="off")
    m2.metric("Moderate / Active", f"{r_good:.1%}", f"{diff_pts:+.1f} pts vs inactive", delta_color="inverse")
    m3.metric("Matching People", f"{len(sub):,}")

    fig = px.bar(
        res,
        x="Tier",
        y="Rate",
        color="Tier",
        text=[f"{r:.1%} (n={n:,})" for r, n in zip(res["Rate"], res["People"])],
        color_discrete_map={"Sedentary / Light": "#c8553d", "Moderate / Active": "#2e8b57"},
    )
    fig.update_layout(height=300, showlegend=False, margin=dict(t=20, b=10), xaxis_title="", yaxis_title="High BP rate", yaxis_tickformat=".0%", yaxis_range=[0, 0.90])
    show_chart(fig)


def show_group_comparison(df):
    st.subheader("3. Compare Any Two Factors Together")
    c1, c2 = st.columns(2)
    label = c1.selectbox("Risk factor", list(FACTOR_MAP), index=3, key="cmp_factor")
    split_label = c2.selectbox("Split by", list(SPLIT_OPTIONS), index=1, key="cmp_split")
    col, split = FACTOR_MAP[label][0], SPLIT_OPTIONS[split_label]

    if col == split:
        st.warning("Pick two different variables to compare.")
        return

    rows = []
    for level, part in df.groupby(split, observed=False):
        t = rate_table(part, col)
        t[split_label] = str(level)
        rows.append(t)
    t = pd.concat(rows) if rows else pd.DataFrame()

    if t.empty:
        st.warning("Not enough people in the filtered selection to compare groups.")
        return

    group_order = [str(v) for v in CATEGORY_ORDER.get(col, [])]
    if group_order:
        t["Group"] = pd.Categorical(t["Group"].astype(str), categories=group_order, ordered=True)
        t = t.sort_values([split_label, "Group"])
    t["Group"] = t["Group"].astype(str)
    split_order = [str(v) for v in CATEGORY_ORDER.get(split, []) if str(v) in t[split_label].values]
    fig = px.line(
        t,
        x="Group",
        y="Rate",
        color=split_label,
        markers=True,
        category_orders={"Group": [str(v) for v in CATEGORY_ORDER.get(col, [])], split_label: split_order},
        hover_data={"People": ":,", "Rate": ":.1%"},
    )
    if split == "Gender":
        fig.for_each_trace(lambda tr: tr.update(line_color=GENDER_COLORS.get(tr.name), marker_color=GENDER_COLORS.get(tr.name)))
    fig.update_traces(line=dict(width=3), marker=dict(size=9))
    fig.update_layout(height=360, margin=dict(t=15, b=10), xaxis_title=label, yaxis_title="High BP rate", yaxis_tickformat=".0%", yaxis_range=[0, 0.95])
    fig.update_xaxes(type="category")
    show_chart(fig)

    if "Lifestyle_Risk_Group" in (col, split):
        st.caption(
            "Lifestyle risk count = number of these that apply to a person: "
            + "; ".join(LIFESTYLE_RISK_FACTORS)
            + "."
        )


def main():
    st.title("Hypertension Risk Analysis")
    st.caption("Interactive data analysis exploring what drives high blood pressure across 5,000 people")

    df = load_clean_data()
    selected = sidebar_filters(df)

    tab_snapshot, tab_story, tab_explore = st.tabs([
        "1. Overall Summary",
        "2. EDA Investigation",
        "3. Interactive Explorer",
    ])

    with tab_snapshot:
        show_overall_snapshot(df)

    with tab_story:
        show_investigation_story(df)

    with tab_explore:
        st.header("3. Explore Filtered Subgroups Live")
        if len(selected) == 0:
            st.warning("No people match your sidebar filters. Widen filters to see charts.")
        else:
            show_factor_explorer(selected)
            st.divider()
            show_exercise_shield_checker(selected)
            st.divider()
            show_group_comparison(selected)


if __name__ == "__main__":
    main()


# """
# Taken help of AI in formulating the code structure and logic, but all the data analysis, charting, and insights are based on my own work and understanding of the dataset.
# """