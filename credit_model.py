from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datset"
MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.joblib"
FEATURE_COLS = ["age", "income", "loan_amount", "loan_to_income_ratio", "income_per_age"]


def load_master_dataset():
    credit_risk = pd.read_csv(DATA_DIR / "credit_risk_dataset.csv")
    german = pd.read_csv(DATA_DIR / "german_credit_data.csv")

    d1 = pd.DataFrame(
        {
            "age": credit_risk["person_age"],
            "income": credit_risk["person_income"],
            "loan_amount": credit_risk["loan_amnt"],
            "target_risk": credit_risk["loan_status"],
        }
    )

    risk_map = {"good": 0, "bad": 1}
    d3 = pd.DataFrame(
        {
            "age": german["Age"],
            "income": np.nan,
            "loan_amount": german["Credit amount"],
            "target_risk": german["Risk"].map(risk_map),
        }
    )

    master_df = pd.concat([d1, d3], ignore_index=True)
    master_df["income"] = master_df["income"].fillna(master_df["income"].median())
    master_df = master_df[master_df["age"] <= 100].copy()

    income_cap = master_df["income"].quantile(0.99)
    master_df["income"] = np.where(
        master_df["income"] > income_cap, income_cap, master_df["income"]
    )
    master_df["loan_to_income_ratio"] = master_df["loan_amount"] / (
        master_df["income"] + 1
    )
    master_df["income_per_age"] = master_df["income"] / master_df["age"]
    master_df = master_df.dropna(subset=["target_risk"])
    return master_df


def build_features(age, income, loan_amount):
    age = float(age)
    income = float(income)
    loan_amount = float(loan_amount)
    return pd.DataFrame(
        [
            {
                "age": age,
                "income": income,
                "loan_amount": loan_amount,
                "loan_to_income_ratio": loan_amount / (income + 1),
                "income_per_age": income / age,
            }
        ]
    )


def train_and_save_model():
    master_df = load_master_dataset()
    X = master_df[FEATURE_COLS]
    y = master_df["target_risk"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "accuracy": accuracy}, MODEL_PATH)
    return model, accuracy


def load_model():
    if not MODEL_PATH.exists():
        return train_and_save_model()[0]
    saved = joblib.load(MODEL_PATH)
    if isinstance(saved, dict) and "model" in saved:
        return saved["model"]
    return saved


def get_model_accuracy():
    if not MODEL_PATH.exists():
        return None
    saved = joblib.load(MODEL_PATH)
    if isinstance(saved, dict):
        return saved.get("accuracy")
    return None


def predict_risk(age, income, loan_amount, model=None):
    if model is None:
        model = load_model()
    features = build_features(age, income, loan_amount)
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])
    label = "High Risk" if prediction == 1 else "Low Risk"
    return {
        "prediction": prediction,
        "label": label,
        "risk_probability": round(probability * 100, 2),
        "features": features.iloc[0].to_dict(),
    }


if __name__ == "__main__":
    trained_model, trained_accuracy = train_and_save_model()
    print(f"Model saved to {MODEL_PATH}")
    print(f"Accuracy Score: {trained_accuracy:.4f}")
