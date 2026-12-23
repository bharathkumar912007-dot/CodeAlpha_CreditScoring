import json
import os
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
META_PATH = BASE_DIR / "model_metadata.json"
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "german.data"

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment_since", "installment_rate", "personal_status_sex", "other_debtors",
    "residence_since", "property_magnitude", "age", "other_payment_plans", "housing",
    "existing_credits", "job", "num_dependents", "own_telephone", "foreign_worker", "credit_risk",
]

FEATURE_COLUMNS = COLUMNS[:-1]

NUMERIC_FIELDS = [
    "duration_months", "credit_amount", "installment_rate",
    "residence_since", "age", "existing_credits", "num_dependents",
]

DROPDOWNS = {
    "checking_status": [
        ("A11", "< 0 DM"),
        ("A12", "0 to 200 DM"),
        ("A13", ">= 200 DM"),
        ("A14", "No checking account"),
    ],
    "credit_history": [
        ("A30", "No credits / all paid back duly"),
        ("A31", "All credits at this bank paid duly"),
        ("A32", "Existing credits paid back duly"),
        ("A33", "Delay in paying off in the past"),
        ("A34", "Critical account / other credits"),
    ],
    "purpose": [
        ("A40", "Car (new)"),
        ("A41", "Car (used)"),
        ("A42", "Furniture / equipment"),
        ("A43", "Radio / television"),
        ("A44", "Domestic appliances"),
        ("A45", "Repairs"),
        ("A46", "Education"),
        ("A48", "Retraining"),
        ("A49", "Business"),
        ("A410", "Others"),
    ],
    "savings_status": [
        ("A61", "< 100 DM"),
        ("A62", "100 to 500 DM"),
        ("A63", "500 to 1000 DM"),
        ("A64", ">= 1000 DM"),
        ("A65", "Unknown / no savings"),
    ],
    "employment_since": [
        ("A71", "Unemployed"),
        ("A72", "< 1 year"),
        ("A73", "1 to 4 years"),
        ("A74", "4 to 7 years"),
        ("A75", ">= 7 years"),
    ],
    "personal_status_sex": [
        ("A91", "Male: divorced/separated"),
        ("A92", "Female: divorced/separated/married"),
        ("A93", "Male: single"),
        ("A94", "Male: married/widowed"),
    ],
    "other_debtors": [
        ("A101", "None"),
        ("A102", "Co-applicant"),
        ("A103", "Guarantor"),
    ],
    "property_magnitude": [
        ("A121", "Real estate"),
        ("A122", "Building society / life insurance"),
        ("A123", "Car or other"),
        ("A124", "Unknown / no property"),
    ],
    "other_payment_plans": [
        ("A141", "Bank"),
        ("A142", "Stores"),
        ("A143", "None"),
    ],
    "housing": [
        ("A151", "Rent"),
        ("A152", "Own"),
        ("A153", "For free"),
    ],
    "job": [
        ("A171", "Unemployed / unskilled non-resident"),
        ("A172", "Unskilled resident"),
        ("A173", "Skilled employee / official"),
        ("A174", "Management / self-employed"),
    ],
    "own_telephone": [
        ("A191", "None"),
        ("A192", "Yes, registered"),
    ],
    "foreign_worker": [
        ("A201", "Yes"),
        ("A202", "No"),
    ],
}

app = Flask(__name__)
_model = None
_meta = {}


def load_or_train_model():
    global _model, _meta
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            _meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        return _model

    # Auto-train fallback if model.pkl wasn't uploaded yet
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_DATA_PATH.exists():
        urllib.request.urlretrieve(DATA_URL, RAW_DATA_PATH)

    df = pd.read_csv(RAW_DATA_PATH, sep=" ", header=None, names=COLUMNS)
    df["target_default"] = (df["credit_risk"] == 2).astype(int)

    X = df.drop(columns=["credit_risk", "target_default"])
    y = df["target_default"]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best_pipe, best_auc = None, None, -1.0
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        if scores.mean() > best_auc:
            best_auc, best_name, best_pipe = float(scores.mean()), name, pipe

    best_pipe.fit(X_train, y_train)
    y_proba = best_pipe.predict_proba(X_test)[:, 1]
    test_auc = float(roc_auc_score(y_test, y_proba))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)

    _meta = {
        "project": "CodeAlpha_CreditScoring",
        "best_model": best_name,
        "cv_roc_auc": round(best_auc, 4),
        "test_roc_auc": round(test_auc, 4),
        "feature_columns": FEATURE_COLUMNS,
        "disclaimer": "Educational ML demonstration only; not a lending or financial decision.",
    }
    META_PATH.write_text(json.dumps(_meta, indent=2), encoding="utf-8")
    _model = best_pipe
    return _model


def parse_input(source):
    row = {}
    for col in FEATURE_COLUMNS:
        val = source.get(col)
        if col in NUMERIC_FIELDS:
            row[col] = float(val) if val not in (None, "") else 0.0
        else:
            row[col] = str(val) if val not in (None, "") else ""
    return pd.DataFrame([row])


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": MODEL_PATH.exists()})


@app.route("/", methods=["GET"])
def index():
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    else:
        meta = _meta
    return render_template("index.html", dropdowns=DROPDOWNS, result=None, error=None, meta=meta)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        model = load_or_train_model()
        if request.is_json:
            payload = request.get_json(force=True)
            df_in = parse_input(payload)
            pred = int(model.predict(df_in)[0])
            proba = float(model.predict_proba(df_in)[0][1])
            label = "High Risk (Default Likely)" if pred == 1 else "Low Risk (Creditworthy)"
            return jsonify({
                "prediction": pred,
                "label": label,
                "default_probability": round(proba, 4),
                "disclaimer": "Educational ML demonstration only; not a lending decision.",
            })

        df_in = parse_input(request.form)
        pred = int(model.predict(df_in)[0])
        proba = float(model.predict_proba(df_in)[0][1])
        label = "High Risk (Default Likely)" if pred == 1 else "Low Risk (Creditworthy)"
        result = {
            "prediction": pred,
            "label": label,
            "probability_pct": f"{proba * 100:.2f}%",
        }
        return render_template("index.html", dropdowns=DROPDOWNS, result=result, error=None, meta=_meta)
    except Exception as exc:
        if request.is_json:
            return jsonify({"error": str(exc)}), 400
        return render_template("index.html", dropdowns=DROPDOWNS, result=None, error=str(exc), meta=_meta), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
