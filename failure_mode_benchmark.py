import argparse
from math import pi
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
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


def fit_model(classifier, X_train, y_train, derived=False, class_weighted=False):
    numeric_features = NUMERIC_FEATURES
    if derived:
        X_train = add_physical_features(X_train)
        numeric_features = NUMERIC_FEATURES + ENGINEERED_FEATURES
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    classifier = clone(classifier)
    if class_weighted:
        classifier.set_params(
            scale_pos_weight=int((y_train == 0).sum()) / int((y_train == 1).sum())
        )
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier),
    ])
    return model.fit(X_train, y_train)


def evaluate_average_precision(classifier, X_train, y_train, X_test, y_test, derived=False):
    model = fit_model(classifier, X_train, y_train, derived=derived)
    if derived:
        X_test = add_physical_features(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    return average_precision_score(y_test, scores)


def stratified_folds(X_train, y_train):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_train, y_train)


def cross_validate_features(classifier, X_train, y_train):
    raw_scores, derived_scores = [], []
    print(f"CV partition: {len(y_train)} training rows ({int(y_train.sum())} positives)")
    print("CV: 5 stratified folds, shuffle=True, random_state=42; unweighted XGBoost")
    for fold, (train_indices, validation_indices) in enumerate(
        stratified_folds(X_train, y_train), start=1
    ):
        scores = []
        for derived in (False, True):
            scores.append(evaluate_average_precision(
                classifier,
                X_train.iloc[train_indices], y_train.iloc[train_indices],
                X_train.iloc[validation_indices], y_train.iloc[validation_indices],
                derived=derived,
            ))
        raw_scores.append(scores[0])
        derived_scores.append(scores[1])
        print(f"Fold {fold}: raw AP={scores[0]:.6f}, derived AP={scores[1]:.6f}")
    print("CV average precision (mean ± population standard deviation):")
    print(f"Raw features: {mean(raw_scores):.6f} ± {pstdev(raw_scores):.6f}")
    print(f"Derived features: {mean(derived_scores):.6f} ± {pstdev(derived_scores):.6f}")
    improved = sum(derived > raw for raw, derived in zip(raw_scores, derived_scores))
    print(f"Derived features improved: {improved}/5 folds")


def select_recall_threshold(y_true, scores, minimum_recall=0.85):
    _, recalls, thresholds = precision_recall_curve(y_true, scores)
    return float(thresholds[recalls[:-1] >= minimum_recall].max())


def analyze_threshold(classifier, X_train, y_train, X_test, y_test):
    oof_scores = np.empty(len(y_train), dtype=float)
    for train_indices, validation_indices in stratified_folds(X_train, y_train):
        model = fit_model(
            classifier, X_train.iloc[train_indices], y_train.iloc[train_indices],
            class_weighted=True,
        )
        oof_scores[validation_indices] = model.predict_proba(
            X_train.iloc[validation_indices]
        )[:, 1]

    threshold = select_recall_threshold(y_train, oof_scores)
    validation_recall = recall_score(y_train, oof_scores >= threshold)
    model = fit_model(classifier, X_train, y_train, class_weighted=True)
    test_scores = model.predict_proba(X_test)[:, 1]
    results = []
    for cutoff in (0.50, threshold):
        predictions = test_scores >= cutoff
        _, false_alarms, missed_failures, _ = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()
        results.append({
            "Threshold": cutoff,
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions),
            "False alarms": int(false_alarms),
            "Missed failures": int(missed_failures),
        })

    print("Configuration: raw-feature XGBoost; training-fold negatives/positives class weights")
    print("Threshold selection: 5-fold training OOF scores; recall target >= 85%")
    print(f"Train positives: {int(y_train.sum())}/{len(y_train)}")
    print(f"Test positives: {int(y_test.sum())}/{len(y_test)}")
    print(f"Validation recall (OOF): {validation_recall:.6f} ({validation_recall:.2%})")
    print("Held-out comparison (score >= threshold):")
    print(pd.DataFrame(results).to_string(
        index=False, float_format="{:.6f}".format,
        formatters={"Threshold": lambda value: "0.50" if value == 0.50 else repr(float(value))},
    ))


def main():
    parser = argparse.ArgumentParser(description="Benchmark the most common failure mode.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--cv", action="store_true",
        help="Compare raw and derived XGBoost features with 5-fold CV on training rows only.",
    )
    modes.add_argument(
        "--threshold-analysis", action="store_true",
        help="Select an 85%-recall cutoff on training OOF scores, then evaluate held-out data.",
    )
    args = parser.parse_args()
    data = pd.read_csv(DATASET_PATH)
    counts = data[FAILURE_MODES].eq(1).sum()
    target = counts.idxmax()
    X = data[NUMERIC_FEATURES + ["Type"]]
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    xgb_baseline = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        random_state=42, eval_metric="logloss", tree_method="hist", n_jobs=1
    )
    if args.cv:
        print(f"Target: {target} ({int(counts[target])} positives overall)")
        cross_validate_features(xgb_baseline, X_train, y_train)
        return
    if args.threshold_analysis:
        print(f"Target: {target} ({int(counts[target])} positives overall)")
        analyze_threshold(xgb_baseline, X_train, y_train, X_test, y_test)
        return

    train_positives = int(y_train.sum())
    train_negatives = len(y_train) - train_positives
    scale_pos_weight = train_negatives / train_positives

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "XGBoost": xgb_baseline,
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
        average_precision = evaluate_average_precision(
            classifier, X_train, y_train, X_test, y_test,
            derived=name == "XGBoost (combined features)",
        )
        average_precisions[name] = average_precision
        print(f"{name} test average precision: {average_precision:.6f}")
    difference = average_precisions["XGBoost (class-weighted)"] - average_precisions["XGBoost"]
    print(f"XGBoost AP difference (class-weighted - unweighted): {difference:+.6f}")
    feature_difference = average_precisions["XGBoost (combined features)"] - average_precisions["XGBoost"]
    print(f"XGBoost AP difference (combined features - baseline): {feature_difference:+.6f}")
    print(f"Test prevalence (no-skill AP reference): {prevalence:.6f} ({prevalence:.2%})")


if __name__ == "__main__":
    main()
