"""
RedShield - explainability / audit trail.

Risk teams don't just want a fraud/legit label - they need to know WHY a
transaction was flagged (to write the chargeback justification, to check
the model isn't relying on a spurious signal, to audit false positives).
This uses SHAP to explain individual predictions from the hardened model,
and saves a global feature-importance summary + a few worked examples
(one true positive, one false positive) as the audit artifact.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import shap

from data import FEATURE_COLUMNS
from baseline_model import load_splits, best_threshold

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "models" / "hardened_gbm.joblib"
OUT_PATH = BASE / "results" / "audit_trail.json"


def explain():
    clf = joblib.load(MODEL_PATH)
    X_train, X_test, y_train, y_test = load_splits()
    threshold = best_threshold(clf, X_test, y_test)

    proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)
    # sklearn GradientBoostingClassifier binary case: shap_values is a
    # single 2D array (contribution to the positive/fraud class).
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    global_importance = {
        feat: round(float(np.abs(shap_values[:, i]).mean()), 5)
        for i, feat in enumerate(FEATURE_COLUMNS)
    }
    global_importance = dict(
        sorted(global_importance.items(), key=lambda kv: kv[1], reverse=True)
    )

    def worked_example(idx: int, tag: str) -> dict:
        contribs = {
            FEATURE_COLUMNS[i]: round(float(shap_values[idx, i]), 4)
            for i in range(len(FEATURE_COLUMNS))
        }
        top_reasons = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        return {
            "case": tag,
            "predicted_fraud_probability": round(float(proba[idx]), 4),
            "true_label": int(y_test[idx]),
            "predicted_label": int(y_pred[idx]),
            "top_3_contributing_features": [
                {"feature": f, "shap_contribution": v} for f, v in top_reasons
            ],
        }

    true_positive_idx = next(
        (i for i in range(len(y_test)) if y_test[i] == 1 and y_pred[i] == 1), None)
    false_positive_idx = next(
        (i for i in range(len(y_test)) if y_test[i] == 0 and y_pred[i] == 1), None)

    audit = {
        "global_feature_importance_mean_abs_shap": global_importance,
        "worked_examples": [
            e for e in [
                worked_example(true_positive_idx, "true_positive") if true_positive_idx is not None else None,
                worked_example(false_positive_idx, "false_positive") if false_positive_idx is not None else None,
            ] if e is not None
        ],
        "note": (
            "SHAP values show each feature's contribution to the fraud "
            "probability for a specific transaction - this is the "
            "explanation a risk analyst or chargeback response would cite, "
            "not just a bare score."
        ),
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(audit, f, indent=2)

    print(json.dumps(audit, indent=2))
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    explain()