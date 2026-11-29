"""Train the placement predictive-analytics models.

Two models, because the platform asks two different questions:

* ``readiness`` - student-level: given this profile, how did similar students
  fare across the whole placement season? (target: ever placed)
* ``drive``     - student x company: how did similar students fare at *this*
  company's drive? (target: selected, among those who were shortlisted)

Both are calibrated so the output can be read as a probability rather than an
arbitrary score, and both report honest cross-validated metrics.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_DIR, MODEL_FEATURES, RANDOM_STATE

READINESS_CATEGORICAL = ["branch"]
DRIVE_CATEGORICAL = ["branch", "company", "role"]


@dataclass
class TrainedModel:
    name: str
    target: str
    pipeline: Pipeline
    numeric_features: list[str]
    categorical_features: list[str]
    metrics: dict = field(default_factory=dict)
    cv_scores: dict = field(default_factory=dict)
    class_balance: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    def report(self) -> str:
        m = self.metrics
        lines = [
            f"Model: {self.name}  (target = {self.target})",
            f"  ROC-AUC   {m.get('roc_auc', float('nan')):.3f}"
            f"   (CV {self.cv_scores.get('mean', float('nan')):.3f} +/- {self.cv_scores.get('std', 0):.3f})",
            f"  Accuracy  {m.get('accuracy', float('nan')):.3f}",
            f"  Precision {m.get('precision', float('nan')):.3f}"
            f"   Recall {m.get('recall', float('nan')):.3f}   F1 {m.get('f1', float('nan')):.3f}",
            f"  Brier     {m.get('brier', float('nan')):.3f}  (lower = better calibrated)",
            f"  Positive class rate: {self.class_balance.get('positive_rate', float('nan')):.1%}"
            f"  on n={self.class_balance.get('n', 0):,}",
        ]
        return "\n".join(lines)


def _build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def _candidates() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=25, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def _prepare(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    if target == "readiness":
        from src.data.preprocess import student_table

        data = student_table(df)
        y = data["ever_placed"].astype(int)
        cat = [c for c in READINESS_CATEGORICAL if c in data.columns]
    elif target == "drive":
        # Restrict to shortlisted candidates: including students filtered out on
        # eligibility would make the model learn the CGPA cutoff and little else.
        data = df[df["was_shortlisted"] == 1].copy()
        y = data["is_selected"].astype(int)
        cat = [c for c in DRIVE_CATEGORICAL if c in data.columns]
    else:
        raise ValueError("target must be 'readiness' or 'drive'")

    num = [c for c in MODEL_FEATURES if c in data.columns]
    return data[num + cat], y, num, cat


def train(df: pd.DataFrame, target: str = "readiness", verbose: bool = True) -> TrainedModel:
    """Fit, select and calibrate the best classifier for ``target``."""
    X, y, num, cat = _prepare(df, target)

    if y.nunique() < 2:
        raise ValueError(f"Target '{target}' has a single class - cannot train.")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    best_name, best_pipe, best_cv = None, None, -np.inf
    leaderboard = {}
    for name, clf in _candidates().items():
        pipe = Pipeline([("prep", _build_preprocessor(num, cat)), ("clf", clf)])
        scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        leaderboard[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
        if verbose:
            print(f"  {name:22} CV ROC-AUC {scores.mean():.3f} +/- {scores.std():.3f}")
        if scores.mean() > best_cv:
            best_name, best_pipe, best_cv = name, pipe, scores.mean()
            best_std = float(scores.std())

    assert best_pipe is not None
    # Calibrate so predict_proba is a usable probability, not a ranking score.
    calibrated = CalibratedClassifierCV(best_pipe, method="isotonic", cv=3)
    calibrated.fit(X_tr, y_tr)

    proba = calibrated.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_te, proba)),
        "accuracy": float(accuracy_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_te, proba)),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        "classification_report": classification_report(y_te, pred, zero_division=0, output_dict=True),
        "leaderboard": leaderboard,
        "selected_algorithm": best_name,
    }

    # Refit the *uncalibrated* pipeline on all data too - SHAP needs the raw
    # estimator, and the calibrated wrapper hides it behind an ensemble.
    best_pipe.fit(X, y)

    model = TrainedModel(
        name=best_name or "unknown",
        target=target,
        pipeline=best_pipe,
        numeric_features=num,
        categorical_features=cat,
        metrics=metrics,
        cv_scores={"mean": best_cv, "std": best_std},
        class_balance={"positive_rate": float(y.mean()), "n": int(len(y))},
    )
    model.calibrated = calibrated  # type: ignore[attr-defined]

    if verbose:
        print(model.report())
    return model


def save(model: TrainedModel) -> None:
    path = MODEL_DIR / f"{model.target}_model.joblib"
    dump(
        {
            "pipeline": model.pipeline,
            "calibrated": getattr(model, "calibrated", None),
            "numeric_features": model.numeric_features,
            "categorical_features": model.categorical_features,
            "name": model.name,
            "target": model.target,
            "metrics": model.metrics,
            "cv_scores": model.cv_scores,
            "class_balance": model.class_balance,
        },
        path,
    )
    with open(MODEL_DIR / f"{model.target}_metrics.json", "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in model.metrics.items() if k != "classification_report"}, fh, indent=2)
    print(f"Saved {model.target} model -> {path}")


def main() -> None:
    from src.data.preprocess import load_processed

    df = load_processed(verbose=True)
    for target in ("readiness", "drive"):
        print(f"\n=== Training '{target}' model ===")
        save(train(df, target=target))


if __name__ == "__main__":
    main()
