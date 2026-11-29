from math import pi
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
DATASET_PATH = Path(__file__).resolve().parent / "data" / "ai4i2020.csv"
ENGINEERED_FEATURES = ["Temperature difference [K]", "Spindle power [W]"]


def add_physical_features(X):
    features = X.copy()
    features["Temperature difference [K]"] = X["Process temperature [K]"] - X["Air temperature [K]"]
    features["Spindle power [W]"] = X["Torque [Nm]"] * X["Rotational speed [rpm]"] * 2 * pi / 60
    return features


def main():
    data = pd.read_csv(DATASET_PATH)
    counts = data[FAILURE_MODES].eq(1).sum()
    target = counts.idxmax()
    X = data[NUMERIC_FEATURES + ["Type"]]
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_positives = int(y_train.sum())
    train_negatives = len(y_train) - train_positives
    scale_pos_weight = train_negatives / train_positives

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            random_state=42, eval_metric="logloss", tree_method="hist", n_jobs=1
        ),
    }
    models["XGBoost (class-weighted)"] = clone(models["XGBoost"]).set_params(
        scale_pos_weight=scale_pos_weight
    )
    models["XGBoost (combined features)"] = clone(models["XGBoost"])
    prevalence = float(y_test.mean())

    print(f"Target: {target} ({int(counts[target])} positives overall)")
    print("Split: stratified 80/20, random_state=42")
    print(f"Train positives: {train_positives}/{len(y_train)}")
    print(f"Test positives: {int(y_test.sum())}/{len(y_test)}")
    print(f"Training scale_pos_weight: {train_negatives}/{train_positives} = {scale_pos_weight:.6f}")
    average_precisions = {}
    for name, classifier in models.items():
        train_features, test_features = X_train, X_test
        numeric_features = NUMERIC_FEATURES
        if name == "XGBoost (combined features)":
            train_features = add_physical_features(X_train)
            test_features = add_physical_features(X_test)
            numeric_features = NUMERIC_FEATURES + ENGINEERED_FEATURES
        preprocessing = ColumnTransformer([
            ("numeric", StandardScaler(), numeric_features),
            ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
        ])
        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ])
        model.fit(train_features, y_train)
        scores = model.predict_proba(test_features)[:, 1]
        average_precision = average_precision_score(y_test, scores)
        average_precisions[name] = average_precision
        print(f"{name} test average precision: {average_precision:.6f}")
    difference = average_precisions["XGBoost (class-weighted)"] - average_precisions["XGBoost"]
    print(f"XGBoost AP difference (class-weighted - unweighted): {difference:+.6f}")
    feature_difference = average_precisions["XGBoost (combined features)"] - average_precisions["XGBoost"]
    print(f"XGBoost AP difference (combined features - baseline): {feature_difference:+.6f}")
    print(f"Test prevalence (no-skill AP reference): {prevalence:.6f} ({prevalence:.2%})")


if __name__ == "__main__":
    main()
