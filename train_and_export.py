"""
One-time script: trains the CatBoost liver-disease model on the real data and
exports everything the Streamlit app needs to run inference without retraining.

Run once:  python train_and_export.py
Produces:  artifacts/catboost_model.cbm, encoders.joblib, severity_config.joblib,
           feature_columns.joblib
"""
import pandas as pd, numpy as np, optuna, warnings, os, joblib, time
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = 'C:/Users/ASUS/Downloads'
ARTIFACTS = os.path.join(ROOT, 'artifacts')
os.makedirs(ARTIFACTS, exist_ok=True)

t0 = time.time()
train_df = pd.read_csv(f'{DATA_ROOT}/train.csv')
test_df = pd.read_csv(f'{DATA_ROOT}/test.csv')

# ---- Data Cleaning (matches notebook Section 3) ----
target_col = 'Liver_Disease_Type'
for df in [train_df, test_df]:
    df.drop(df[df[target_col] == 'Liver_Cancer'].index, inplace=True)
    df.dropna(subset=[target_col], inplace=True)
    df[target_col].replace({'Hepatitis_B': 'Hepatitis', 'Hepatitis_C': 'Hepatitis'}, inplace=True)
print('Classes:', sorted(train_df[target_col].unique()))

# ---- Feature Engineering (matches notebook Section 4) ----
def add_features(df):
    df = df.copy()
    for col in ['AST', 'ALT', 'Bilirubin', 'Albumin', 'Alk_Phosphatase']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median())
    df['AST_ALT_ratio'] = df['AST'] / (df['ALT'] + 1)
    df['AST_dominance'] = df['AST'] / (df['AST'] + df['ALT'] + 1)
    df['Damage_Function_Ratio'] = df['Bilirubin'] / (df['Albumin'] + 1)
    df['Albumin_drop'] = (4.0 - df['Albumin']) / 4.0
    return df

train_df = add_features(train_df)
test_df = add_features(test_df)

# ---- Encoding (matches notebook Section 5, FIXED to keep one encoder per column) ----
drop_cols = ['Patient_ID', 'Occupation', 'Marital_Status', 'Urban_Rural', 'Hygiene',
             'Alcohol_Consumption', 'Alcohol_Level_Score']
train_df.drop(columns=[c for c in drop_cols if c in train_df.columns], inplace=True)
test_df.drop(columns=[c for c in drop_cols if c in test_df.columns], inplace=True)

le_target = LabelEncoder()
train_df[target_col] = le_target.fit_transform(train_df[target_col])
test_df[target_col] = le_target.transform(test_df[target_col])

encoders = {}
for col in [c for c in train_df.columns if train_df[c].dtype == 'object' and c != target_col]:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    test_df[col] = test_df[col].astype(str).map(lambda x: x if x in le.classes_ else le.classes_[0])
    test_df[col] = le.transform(test_df[col])
    encoders[col] = le

X_train = train_df.drop(columns=[target_col]).fillna(train_df.mean())
y_train = train_df[target_col]
X_test = test_df.drop(columns=[target_col]).fillna(train_df.mean())
y_test = test_df[target_col]
print('X_train:', X_train.shape, '| X_test:', X_test.shape)

# ---- Targeted Optuna (matches notebook Section 6, 20 trials) ----
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, stratify=y_train, random_state=42)

alcoholic_idx = le_target.transform(['Alcoholic_Liver_Disease'])[0]
cirrhosis_idx = le_target.transform(['Cirrhosis'])[0]
n_classes = len(np.unique(y_train))

def objective(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 350, 600),
        'depth': trial.suggest_int('depth', 5, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.07),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 3, 8),
        'border_count': trial.suggest_int('border_count', 64, 200),
        'loss_function': 'MultiClass',
        'eval_metric': 'MultiClass',
        'random_state': 42,
        'verbose': 0
    }
    weights = [1.0] * n_classes
    weights[alcoholic_idx] = trial.suggest_float('w_alcoholic', 1.0, 1.5)
    weights[cirrhosis_idx] = trial.suggest_float('w_cirrhosis', 1.0, 1.5)
    m = CatBoostClassifier(**params, class_weights=weights)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], early_stopping_rounds=30, verbose=0)
    return f1_score(y_val, m.predict(X_val), average='macro')

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)
print(f'Best Macro F1 (val): {study.best_value:.4f}')
print(f'[time after optuna: {time.time()-t0:.1f}s]')

# ---- Final Model (matches notebook Section 7) ----
best_params = dict(study.best_params)
w_alcoholic = best_params.pop('w_alcoholic')
w_cirrhosis = best_params.pop('w_cirrhosis')
weights = [1.0] * n_classes
weights[alcoholic_idx] = w_alcoholic
weights[cirrhosis_idx] = w_cirrhosis

final_model = CatBoostClassifier(
    **best_params, loss_function='MultiClass', eval_metric='MultiClass',
    random_state=42, class_weights=weights, verbose=0)
final_model.fit(X_train, y_train)
print(f'Final model trained. [time: {time.time()-t0:.1f}s]')

# ---- Severity config (matches notebook Section 9) ----
REF = {
    'AST_upper': 40.0,
    'ALT_upper': 56.0,
    'Bilirubin_upper': 1.2,
    'Alk_Phosphatase_upper': 147.0,
    'Albumin_lower': 3.5,
}

def compute_severity_score(df):
    ast_dev = ((df['AST'] - REF['AST_upper']) / REF['AST_upper']).clip(lower=0)
    alt_dev = ((df['ALT'] - REF['ALT_upper']) / REF['ALT_upper']).clip(lower=0)
    bili_dev = ((df['Bilirubin'] - REF['Bilirubin_upper']) / REF['Bilirubin_upper']).clip(lower=0)
    alp_dev = ((df['Alk_Phosphatase'] - REF['Alk_Phosphatase_upper']) / REF['Alk_Phosphatase_upper']).clip(lower=0)
    alb_dev = ((REF['Albumin_lower'] - df['Albumin']) / REF['Albumin_lower']).clip(lower=0)
    raw = 0.25 * bili_dev + 0.25 * alb_dev + 0.20 * ast_dev + 0.20 * alt_dev + 0.10 * alp_dev
    return (raw * 100).clip(upper=100)

normal_idx = le_target.transform(['Normal'])[0]
train_scores_diseased = compute_severity_score(train_df[train_df[target_col] != normal_idx])
low_cut, high_cut = train_scores_diseased.quantile([0.33, 0.66])
print(f'Severity cutoffs -> Mild: <{low_cut:.1f} | Moderate: <{high_cut:.1f} | Severe: >={high_cut:.1f}')

severity_config = {'REF': REF, 'low_cut': float(low_cut), 'high_cut': float(high_cut)}

# ---- Save artifacts ----
final_model.save_model(os.path.join(ARTIFACTS, 'catboost_model.cbm'))
joblib.dump({'encoders': encoders, 'le_target': le_target}, os.path.join(ARTIFACTS, 'encoders.joblib'))
joblib.dump(severity_config, os.path.join(ARTIFACTS, 'severity_config.joblib'))
joblib.dump(list(X_train.columns), os.path.join(ARTIFACTS, 'feature_columns.joblib'))

print(f'\nArtifacts saved to {ARTIFACTS}')
print(f'[TOTAL TIME: {time.time()-t0:.1f}s]')
