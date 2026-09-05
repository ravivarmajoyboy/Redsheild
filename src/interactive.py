"""
RedShield - interactive demo.

Lets you type in a transaction's feature values and see, live:
    1. Baseline model's fraud verdict + probability
    2. Hardened model's fraud verdict + probability
    3. SHAP explanation - which features drove the decision
    4. Optional: run the evasion attack on YOUR transaction and see if it
       can be perturbed past detection

Requires main.py to have been run at least once (needs the saved models).

Run: python interactive.py
"""
import sys
import numpy as np
import joblib
import shap

from data import FEATURE_COLUMNS, FEATURE_BOUNDS
from baseline_model import best_threshold, load_splits
from attack_blackbox import blackbox_attack

MODEL_DIR = "../models"

FEATURE_PROMPTS = {
    "amount": "Transaction amount in INR (e.g. 500, 50000)",
    "hour_of_day": "Hour of day, 0-23 (e.g. 14 for 2 PM, 3 for 3 AM)",
    "txn_velocity_1h": "Number of transactions by this user in the last hour (e.g. 1, 10)",
    "device_change": "New/unrecognized device? 1 = yes, 0 = no",
    "geo_mismatch": "Billing address vs. IP location mismatch? 1 = yes, 0 = no",
    "merchant_risk_score": "Merchant risk score, 0.0 (safe) to 1.0 (high risk)",
}


def load_models():
    try:
        baseline = joblib.load(f"{MODEL_DIR}/baseline_gbm.joblib")
        hardened = joblib.load(f"{MODEL_DIR}/hardened_gbm.joblib")
    except FileNotFoundError:
        print("Models not found. Run 'python main.py' first to train and save them.")
        sys.exit(1)
    return baseline, hardened


def prompt_transaction() -> np.ndarray:
    print("\nEnter transaction details (press Enter for a suggested default):\n")
    defaults = {
        "amount": "1500", "hour_of_day": "14", "txn_velocity_1h": "1",
        "device_change": "0", "geo_mismatch": "0", "merchant_risk_score": "0.2",
    }
    values = []
    for feat in FEATURE_COLUMNS:
        lo, hi = FEATURE_BOUNDS[feat]
        while True:
            raw = input(f"  {FEATURE_PROMPTS[feat]} [{defaults[feat]}]: ").strip()
            raw = raw or defaults[feat]
            try:
                val = float(raw)
            except ValueError:
                print("    Not a number, try again.")
                continue
            if not (lo <= val <= hi):
                print(f"    Must be between {lo} and {hi}, try again.")
                continue
            values.append(val)
            break
    return np.array([values], dtype=np.float32)


def verdict(clf, X: np.ndarray, threshold: float) -> tuple[float, bool]:
    proba = clf.predict_proba(X)[:, 1][0]
    return proba, proba >= threshold


def explain_one(clf, X: np.ndarray, X_train_bg: np.ndarray) -> list:
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    contribs = list(zip(FEATURE_COLUMNS, shap_values[0]))
    contribs.sort(key=lambda kv: abs(kv[1]), reverse=True)
    return contribs


def main():
    print("=" * 60)
    print("RedShield - Interactive Transaction Check")
    print("=" * 60)

    baseline, hardened = load_models()
    X_train, X_test, y_train, y_test = load_splits()
    base_threshold = best_threshold(baseline, X_test, y_test)
    hard_threshold = best_threshold(hardened, X_test, y_test)

    while True:
        X = prompt_transaction()

        base_proba, base_flag = verdict(baseline, X, base_threshold)
        hard_proba, hard_flag = verdict(hardened, X, hard_threshold)

        print("\n--- Verdict ---")
        print(f"Baseline model:  {'FRAUD' if base_flag else 'legit':<6}  "
              f"(fraud probability: {base_proba:.1%}, threshold: {base_threshold:.2f})")
        print(f"Hardened model:  {'FRAUD' if hard_flag else 'legit':<6}  "
              f"(fraud probability: {hard_proba:.1%}, threshold: {hard_threshold:.2f})")

        print("\n--- Why (hardened model's top reasons) ---")
        contribs = explain_one(hardened, X, X_train)
        for feat, val in contribs[:3]:
            direction = "pushes toward FRAUD" if val > 0 else "pushes toward legit"
            print(f"  {feat:<22} contribution={val:+.3f}  ({direction})")

        if hard_flag:
            run_attack = input(
                "\nThe hardened model flagged this as fraud. Try to evade detection "
                "with an adversarial perturbation? [y/N]: ").strip().lower()
            if run_attack == "y":
                print("Running black-box evasion attack against this exact transaction...")
                X_adv, _ = blackbox_attack(hardened, X, sample_size=1, retries=60)
                adv_proba, adv_flag = verdict(hardened, X_adv, hard_threshold)
                diff = X_adv[0] - X[0]
                if np.allclose(diff, 0, atol=1e-3):
                    print("\nNo perturbation found within realistic transaction bounds - "
                          "this transaction's fraud signal is strong enough that the "
                          "attack couldn't find a way to disguise it as legitimate.")
                else:
                    print(f"\nOriginal:    {X[0]}")
                    print(f"Perturbed:   {np.round(X_adv[0], 2)}")
                    print(f"New verdict: {'still FRAUD' if adv_flag else 'now LEGIT (evaded!)'}  "
                          f"(fraud probability: {adv_proba:.1%}, was {hard_proba:.1%})")

        again = input("\nCheck another transaction? [y/N]: ").strip().lower()
        if again != "y":
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
