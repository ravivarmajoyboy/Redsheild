"""
RedShield - baseline fraud/risk classifier (defender).
 
Gradient boosting classifier over the transaction features. This is the
model an attacker will later try to evade, and the model that gets
hardened via adversarial retraining.
"""
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
 
from data import FEATURE_COLUMNS, generate_dataset
 
 
def load_splits(seed: int = 42):
    df = generate_dataset(seed=seed)
    X = df[FEATURE_COLUMNS].values
    y = df["is_fraud"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    return X_train, X_test, y_train, y_test
 
 
def train_baseline(X_train, y_train, seed: int = 42) -> GradientBoostingClassifier:
    clf = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.1,
        random_state=seed,
    )
    # GradientBoostingClassifier has no class_weight param, and with a ~6%
    # fraud rate the default 0.5 threshold makes it default to predicting
    # "legit" for most fraud. Fix with inverse-frequency sample weights so
    # each fraud example counts proportionally to its rarity.
    neg, pos = np.bincount(y_train)
    sample_weight = np.where(y_train == 1, neg / pos, 1.0)
    clf.fit(X_train, y_train, sample_weight=sample_weight)
    return clf
 
 
def best_threshold(clf, X_val, y_val) -> float:
    """Pick the probability threshold that maximizes F1 on a validation slice,
    instead of relying on the default 0.5 cutoff."""
    y_proba = clf.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 37)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t
 
 
def evaluate(clf, X_test, y_test, label: str = "model", threshold: float = 0.5,
             verbose: bool = False) -> dict:
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    if verbose:
        print(f"[{label}] precision={metrics['precision']:.3f}  recall={metrics['recall']:.3f}  "
              f"f1={metrics['f1']:.3f}  roc_auc={metrics['roc_auc']:.3f}")
    return metrics
 
 
if __name__ == "__main__":
    import os
    X_train, X_test, y_train, y_test = load_splits()
    clf = train_baseline(X_train, y_train)
    evaluate(clf, X_test, y_test, label="baseline (pre-attack)")
    os.makedirs("../models", exist_ok=True)
    joblib.dump(clf, "../models/baseline_gbm.joblib")
    print("Saved baseline model -> models/baseline_gbm.joblib")
 
