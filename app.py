import os
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(ROOT, 'artifacts')

st.set_page_config(page_title='LiverLens — Liver Disease Risk Predictor', layout='wide', page_icon='🫀')

# Chart-surface / ink tokens (dataviz skill's validated dark-mode reference palette)
SURFACE = '#1a1a19'
CARD = '#262624'
PRIMARY_INK = '#ffffff'
SECONDARY_INK = '#c3c2b7'
MUTED_INK = '#898781'
HAIRLINE = '#2c2c2a'
BORDER = 'rgba(255,255,255,0.10)'
ACCENT = '#CC785C'

STATUS = {
    'None':     {'hex': '#0ca30c', 'icon': '✓',  'word': 'Healthy range'},
    'Mild':     {'hex': '#fab219', 'icon': '!',  'word': 'Mild'},
    'Moderate': {'hex': '#ec835a', 'icon': '‼',  'word': 'Moderate'},
    'Severe':   {'hex': '#d03b3b', 'icon': '⛔', 'word': 'Severe'},
}

st.markdown(f"""
<style>
#MainMenu, footer, header {{visibility: hidden;}}
html, body, [class*="css"] {{
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
}}
.block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px;}}

h1 {{font-weight: 700; letter-spacing: -0.02em; color: {PRIMARY_INK};}}
h3 {{font-weight: 650;}}
p, li {{color: {SECONDARY_INK};}}

div[data-testid="stForm"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.75rem 1.75rem 0.5rem 1.75rem;
}}
div[data-testid="stForm"] h3 {{
    color: {ACCENT};
    border-bottom: 1px solid {HAIRLINE};
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
    border-radius: 14px !important;
}}

div[data-testid="stFormSubmitButton"] button {{
    background-color: {ACCENT};
    color: {SURFACE};
    font-weight: 650;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 0;
}}
div[data-testid="stFormSubmitButton"] button:hover {{
    background-color: #B8694E;
    color: white;
}}

[data-testid="stExpander"] {{
    border: 1px solid {BORDER};
    border-radius: 12px;
}}

/* ---- Stat tile (KPI) ---- */
.stat-tile {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    height: 100%;
}}
.stat-tile .stat-label {{
    color: {MUTED_INK};
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.4rem;
}}
.stat-tile .stat-value {{
    color: {PRIMARY_INK};
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.15;
}}
.stat-tile .stat-sub {{
    color: {SECONDARY_INK};
    font-size: 0.88rem;
    margin-top: 0.5rem;
}}

/* ---- Meter (same-ramp progress track) ---- */
.meter-track {{
    width: 100%;
    height: 10px;
    border-radius: 6px;
    margin-top: 0.7rem;
    overflow: hidden;
}}
.meter-fill {{
    height: 100%;
    border-radius: 6px;
}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load artifacts (once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = CatBoostClassifier()
    model.load_model(os.path.join(ARTIFACTS, 'catboost_model.cbm'))
    enc = joblib.load(os.path.join(ARTIFACTS, 'encoders.joblib'))
    severity_config = joblib.load(os.path.join(ARTIFACTS, 'severity_config.joblib'))
    feature_columns = joblib.load(os.path.join(ARTIFACTS, 'feature_columns.joblib'))
    explainer = shap.TreeExplainer(model)
    return model, enc['encoders'], enc['le_target'], severity_config, feature_columns, explainer

model, encoders, le_target, severity_config, feature_columns, explainer = load_artifacts()
REF = severity_config['REF']
LOW_CUT, HIGH_CUT = severity_config['low_cut'], severity_config['high_cut']

# ---------------------------------------------------------------------------
# Fields NOT shown on the form: these ranked lowest in the model's own SHAP
# global-importance analysis, so we quietly fill them with the typical
# (median/mode) value from the training data instead of asking the user.
# ---------------------------------------------------------------------------
LOW_IMPACT_DEFAULTS = {
    'Alk_Phosphatase': 100.0,
    'Age': 45,
    'Gender': 'Male',
    'Obesity_Class': 'Overweight',
    'Diet_Quality': 'Average',
    'Physical_Activity': 'Sedentary',
    'Sleep_Hours': 6.8,
    'Comorb_Hypertension': 'No',
}

# ---------------------------------------------------------------------------
# Feature engineering + severity (must match train_and_export.py exactly)
# ---------------------------------------------------------------------------
def add_features(df):
    df = df.copy()
    for col in ['AST', 'ALT', 'Bilirubin', 'Albumin', 'Alk_Phosphatase']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['AST_ALT_ratio'] = df['AST'] / (df['ALT'] + 1)
    df['AST_dominance'] = df['AST'] / (df['AST'] + df['ALT'] + 1)
    df['Damage_Function_Ratio'] = df['Bilirubin'] / (df['Albumin'] + 1)
    df['Albumin_drop'] = (4.0 - df['Albumin']) / 4.0
    return df

def compute_severity_score(df):
    ast_dev = ((df['AST'] - REF['AST_upper']) / REF['AST_upper']).clip(lower=0)
    alt_dev = ((df['ALT'] - REF['ALT_upper']) / REF['ALT_upper']).clip(lower=0)
    bili_dev = ((df['Bilirubin'] - REF['Bilirubin_upper']) / REF['Bilirubin_upper']).clip(lower=0)
    alp_dev = ((df['Alk_Phosphatase'] - REF['Alk_Phosphatase_upper']) / REF['Alk_Phosphatase_upper']).clip(lower=0)
    alb_dev = ((REF['Albumin_lower'] - df['Albumin']) / REF['Albumin_lower']).clip(lower=0)
    raw = 0.25 * bili_dev + 0.25 * alb_dev + 0.20 * ast_dev + 0.20 * alt_dev + 0.10 * alp_dev
    return (raw * 100).clip(upper=100)

def severity_level(score, predicted_label):
    if predicted_label == 'Normal' or score <= 0:
        return 'None'
    if score < LOW_CUT:
        return 'Mild'
    elif score < HIGH_CUT:
        return 'Moderate'
    return 'Severe'

SEVERITY_NOTE = {
    'None': 'All entered values fall within normal reference ranges.',
    'Mild': 'Early-stage severity — some values are outside normal range but only mildly.',
    'Moderate': 'Noticeable severity — several values are meaningfully outside normal range.',
    'Severe': 'High severity — multiple values are far outside normal range.',
}

def hex_to_rgba(hex_color, alpha):
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return f'rgba({r},{g},{b},{alpha})'

# Dark-surface styling for every matplotlib figure (fixes the SHAP waterfall,
# which otherwise renders with its default white background inside the dark card)
plt.rcParams.update({
    'figure.facecolor': CARD, 'savefig.facecolor': CARD, 'axes.facecolor': CARD,
    'axes.edgecolor': HAIRLINE, 'axes.labelcolor': PRIMARY_INK,
    'text.color': PRIMARY_INK, 'xtick.color': MUTED_INK, 'ytick.color': PRIMARY_INK,
    'grid.color': HAIRLINE,
})

# ---------------------------------------------------------------------------
# Human-readable labels for the SHAP table / plain-English section
# ---------------------------------------------------------------------------
FEATURE_LABELS = {
    'AST': 'AST (liver enzyme)', 'ALT': 'ALT (liver enzyme)', 'Bilirubin': 'Bilirubin level',
    'Albumin': 'Albumin level', 'Platelets': 'Platelet count', 'Alk_Phosphatase': 'Alkaline Phosphatase',
    'Liver_Function_Test': 'Liver Function Test result', 'Age': 'Age', 'Gender': 'Gender', 'BMI': 'BMI',
    'Diet_Quality': 'Diet quality', 'Physical_Activity': 'Physical activity level', 'Sleep_Hours': 'Sleep hours',
    'Smoking_Status': 'Smoking status', 'Obesity_Class': 'Weight/obesity category',
    'Sym_Fatigue': 'Fatigue symptom', 'Sym_Jaundice': 'Jaundice symptom', 'Sym_Abdominal_Pain': 'Abdominal pain',
    'Sym_Itching': 'Itching symptom', 'Sym_Ascites': 'Fluid accumulation (ascites)',
    'Sym_Dark_Urine': 'Dark urine symptom', 'Sym_Weight_Loss': 'Unexplained weight loss',
    'Comorb_Diabetes': 'Diabetes history', 'Comorb_Hypertension': 'Hypertension history',
    'Comorb_Genetic_History': 'Family history of liver disease',
    'AST_ALT_ratio': 'AST/ALT ratio', 'AST_dominance': 'AST dominance', 'Damage_Function_Ratio': 'Liver damage ratio',
    'Albumin_drop': 'Albumin drop indicator',
}

def unique_vals(col):
    return list(encoders[col].classes_)

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title('🫀 LiverLens — Liver Disease Risk Predictor')
st.caption('Enter a patient\'s values below to get a predicted diagnosis, severity level, and an explanation of why.')
st.caption('Only the factors that most influence this model\'s predictions are asked for below — the rest are '
           'set to typical values automatically, so this stays quick to fill in.')

with st.expander('ℹ️ Biomarker ranges — 2-minute guide', expanded=True):
    st.markdown("""
| Biomarker | Normal range | Outside this range, commonly seen in |
|---|---|---|
| **AST** | 10 – 40 U/L | Hepatitis, Alcoholic Liver Disease, Cirrhosis |
| **ALT** | 7 – 56 U/L | Hepatitis, Fatty Liver |
| **Bilirubin** | 0.1 – 1.2 mg/dL | Cirrhosis, Hepatitis (causes jaundice) |
| **Albumin** | 3.5 – 5.0 g/dL | Cirrhosis, when **lower** than normal |
| **Platelets** | 150 – 400 (x10⁹/L) | Cirrhosis, when **lower** than normal |
| **Liver Function Test** | Normal | Slightly Abnormal → Fatty Liver · Abnormal → Hepatitis · Severely Abnormal → Cirrhosis |

⚠️ This is a general reference, not a fixed rule — the model combines all values together, and the
SHAP explanation below the prediction shows the *actual* reasoning for the specific values you enter.
""")

with st.form('patient_form'):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader('Biomarkers')
        ALT = st.number_input('ALT', min_value=10.0, max_value=135.0, value=37.65, help='Trained range: 10–135 U/L')
        AST = st.number_input('AST', min_value=10.0, max_value=126.0, value=35.75, help='Trained range: 10–126 U/L')
        Bilirubin = st.number_input('Bilirubin', min_value=0.3, max_value=4.2, value=0.99, help='Trained range: 0.3–4.2 mg/dL')
        Albumin = st.number_input('Albumin', min_value=2.61, max_value=5.0, value=3.99, help='Trained range: 2.61–5.0 g/dL')
        Platelets = st.number_input('Platelets', min_value=21, max_value=399, value=258, help='Trained range: 21–399')
        Liver_Function_Test = st.selectbox('Liver Function Test', unique_vals('Liver_Function_Test'))

    with col2:
        st.subheader('Lifestyle')
        BMI = st.number_input('BMI', min_value=15.0, max_value=43.7, value=26.0, help='Trained range: 15–43.7')
        Smoking_Status = st.selectbox('Smoking Status', unique_vals('Smoking_Status'))

    with col3:
        st.subheader('Liver-Specific Parameters')
        Sym_Fatigue = st.selectbox('Fatigue', unique_vals('Sym_Fatigue'))
        Sym_Jaundice = st.selectbox('Jaundice', unique_vals('Sym_Jaundice'))
        Sym_Abdominal_Pain = st.selectbox('Abdominal Pain', unique_vals('Sym_Abdominal_Pain'))
        Sym_Itching = st.selectbox('Itching', unique_vals('Sym_Itching'))
        Sym_Ascites = st.selectbox('Ascites (fluid accumulation)', unique_vals('Sym_Ascites'))
        Sym_Dark_Urine = st.selectbox('Dark Urine', unique_vals('Sym_Dark_Urine'))
        Sym_Weight_Loss = st.selectbox('Unexplained Weight Loss', unique_vals('Sym_Weight_Loss'))
        Comorb_Diabetes = st.selectbox('Diabetes History', unique_vals('Comorb_Diabetes'))
        Comorb_Genetic_History = st.selectbox('Family History of Liver Disease', unique_vals('Comorb_Genetic_History'))

    submitted = st.form_submit_button('Predict', width='stretch')

if submitted:
    raw_input = {
        'BMI': BMI, 'Smoking_Status': Smoking_Status,
        'Sym_Fatigue': Sym_Fatigue, 'Sym_Jaundice': Sym_Jaundice,
        'Sym_Abdominal_Pain': Sym_Abdominal_Pain, 'Sym_Itching': Sym_Itching, 'Sym_Ascites': Sym_Ascites,
        'Sym_Dark_Urine': Sym_Dark_Urine, 'Sym_Weight_Loss': Sym_Weight_Loss,
        'Comorb_Diabetes': Comorb_Diabetes, 'Comorb_Genetic_History': Comorb_Genetic_History,
        'ALT': ALT, 'AST': AST, 'Bilirubin': Bilirubin, 'Albumin': Albumin, 'Platelets': Platelets,
        'Liver_Function_Test': Liver_Function_Test,
        **LOW_IMPACT_DEFAULTS,
    }
    row = pd.DataFrame([raw_input])
    row = add_features(row)

    for col, le in encoders.items():
        row[col] = row[col].astype(str)
        row[col] = row[col].map(lambda x: x if x in le.classes_ else le.classes_[0])
        row[col] = le.transform(row[col])

    row = row[feature_columns]

    probs = model.predict_proba(row)[0]
    pred_idx = int(np.argmax(probs))
    pred_name = le_target.inverse_transform([pred_idx])[0]

    sev_score = float(compute_severity_score(row).iloc[0])
    sev_level = severity_level(sev_score, pred_name)

    st.write('')

    sev_score_10 = sev_score / 10
    status = STATUS[sev_level]

    if sev_level == 'None' and pred_name != 'Normal':
        severity_caption = ('Blood biomarkers are within normal range — this diagnosis is driven mainly by '
                             'the symptoms/history entered, not by abnormal lab values.')
    else:
        severity_caption = SEVERITY_NOTE[sev_level]

    # ---- 1 & 2. KPI row: Predicted Diagnosis + Severity (stat tiles) ----
    kpi1, kpi2 = st.columns(2)
    with kpi1:
        st.markdown(f"""
        <div class="stat-tile">
            <div class="stat-label">🩺 Predicted Diagnosis</div>
            <div class="stat-value">{pred_name.replace("_", " ")}</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi2:
        fill_pct = min(100, max(0, sev_score_10 / 10 * 100))
        st.markdown(f"""
        <div class="stat-tile">
            <div class="stat-label">Severity</div>
            <div class="stat-value" style="color:{status['hex']}">{status['icon']} {status['word']}
                <span style="font-size:1rem;color:{SECONDARY_INK};font-weight:500;">&nbsp;&nbsp;{sev_score_10:.1f} / 10</span>
            </div>
            <div class="meter-track" style="background:{hex_to_rgba(status['hex'], 0.18)}">
                <div class="meter-fill" style="width:{fill_pct}%;background:{status['hex']}"></div>
            </div>
            <div class="stat-sub">{severity_caption}</div>
        </div>
        """, unsafe_allow_html=True)
    st.write('')

    # ---- 3. Dynamic SHAP waterfall ----
    with st.container(border=True):
        st.subheader('🔎 SHAP Waterfall Plot')
        explanation = explainer(row)
        single = explanation[0, :, pred_idx]
        single.feature_names = list(row.columns)
        fig = plt.figure()
        shap.plots.waterfall(single, max_display=12, show=False)
        plt.title(f'SHAP Waterfall Plot for predicted class: {pred_name}')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ---- 4. Contribution table ----
    with st.container(border=True):
        st.subheader('📋 Feature Contribution Table')
        contrib_df = pd.DataFrame({
            'Feature': [FEATURE_LABELS.get(f, f) for f in row.columns],
            'Value': [raw_input.get(f, row.iloc[0][f]) for f in row.columns],
            'SHAP Value': single.values,
        })
        contrib_df['Effect'] = np.where(contrib_df['SHAP Value'] > 0, '⬆ Increases risk', '⬇ Decreases risk')
        contrib_df = contrib_df.reindex(contrib_df['SHAP Value'].abs().sort_values(ascending=False).index)
        contrib_df['Impact'] = contrib_df['SHAP Value'].abs()
        contrib_df['Value'] = contrib_df['Value'].astype(str)
        contrib_df['SHAP Value'] = contrib_df['SHAP Value'].round(3)
        st.dataframe(
            contrib_df[['Feature', 'Value', 'Effect', 'SHAP Value', 'Impact']],
            width='stretch', hide_index=True,
            column_config={
                'Impact': st.column_config.ProgressColumn(
                    'Relative Impact', min_value=0.0,
                    max_value=float(contrib_df['Impact'].max()) or 1.0, format=' ',
                ),
                'SHAP Value': st.column_config.NumberColumn(format='%.3f'),
            },
        )

    # ---- 5. Plain-English explanation ----
    with st.container(border=True):
        st.subheader('💬 What This Means (in plain English)')
        top_pos = contrib_df[contrib_df['SHAP Value'] > 0].head(3)
        top_neg = contrib_df[contrib_df['SHAP Value'] < 0].head(3)

        lines = [f"The model predicts **{pred_name.replace('_', ' ')}** and rates the severity as "
                 f"**{sev_level}** ({sev_score_10:.1f}/10)."]
        if len(top_pos):
            lines.append("**Factors that pushed toward this diagnosis:**")
            for _, r in top_pos.iterrows():
                lines.append(f"- Your **{r['Feature']}** (value: {r['Value']}) increased the predicted risk.")
        if len(top_neg):
            lines.append("**Factors that pushed away from this diagnosis:**")
            for _, r in top_neg.iterrows():
                lines.append(f"- Your **{r['Feature']}** (value: {r['Value']}) decreased the predicted risk.")
        lines.append("\n*This is a decision-support tool, not a medical diagnosis. Please consult a doctor for confirmation.*")
        st.markdown('\n'.join(lines))
