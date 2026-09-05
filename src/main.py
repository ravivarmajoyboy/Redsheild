"""
RedShield - end-to-end pipeline.

    1. Train baseline fraud classifier (defender)
    2. Train differentiable surrogate of the baseline
    3. Run PGD evasion attack against the surrogate, test transfer to the real GBM
    4. Harden: retrain GBM on original data + discovered adversarial fraud examples
    5. Re-run the SAME attack against the hardened model
    6. Black-box attack (ZOO, query-only, no surrogate) against both models
    7. Report precision / recall / evasion-rate BEFORE vs AFTER hardening

Run: python main.py
"""
import sys
import os
import numpy as np
import joblib

from data import FEATURE_COLUMNS
from baseline_model import load_splits, train_baseline, evaluate, best_threshold
from surrogate import train_surrogate
from attack import pgd_attack, evasion_success_rate
from attack_blackbox import blackbox_attack, blackbox_evasion_rate
from harden import harden_model


def status(msg: str):
    print(f"[*] {msg}", flush=True)


def main():
    status("Loading data...")
    X_train, X_test, y_train, y_test = load_splits()
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0) + 1e-6

    status("Training baseline classifier...")
    baseline = train_baseline(X_train, y_train)
    threshold = best_threshold(baseline, X_test, y_test)
    baseline_metrics = evaluate(baseline, X_test, y_test, label="baseline (pre-attack)",
                                 threshold=threshold)

    status("Training surrogate model for gradient attack...")
    surrogate = train_surrogate(baseline, X_train, feature_mean, feature_std, verbose=False)

    fraud_mask_test = y_test == 1
    X_fraud_test = X_test[fraud_mask_test]
    y_fraud_test = y_test[fraud_mask_test]

    status("Running PGD evasion attack against baseline...")
    X_adv = pgd_attack(surrogate, X_fraud_test, feature_mean, feature_std)
    pre_harden_evasion = evasion_success_rate(baseline, X_adv, y_fraud_test, threshold=threshold)

    fraud_mask_train = y_train == 1
    X_fraud_train = X_train[fraud_mask_train]
    status("Generating adversarial training examples...")
    X_adv_train = pgd_attack(surrogate, X_fraud_train, feature_mean, feature_std)

    status("Hardening model on adversarial examples...")
    hardened = harden_model(X_train, y_train, X_adv_train)
    hardened_threshold = best_threshold(hardened, X_test, y_test)
    hardened_metrics = evaluate(hardened, X_test, y_test, label="hardened (clean test set)",
                                 threshold=hardened_threshold)

    status("Re-testing PGD attack against hardened model...")
    post_harden_evasion = evasion_success_rate(hardened, X_adv, y_fraud_test, threshold=hardened_threshold)

    status("Running black-box ZOO attack against baseline (slow, please wait)...")
    X_adv_bb_base, _ = blackbox_attack(baseline, X_fraud_test, sample_size=40, retries=3)
    bb_base_rate = blackbox_evasion_rate(baseline, X_adv_bb_base, threshold=threshold)

    status("Running black-box ZOO attack against hardened model (slow, please wait)...")
    X_adv_bb_hard, _ = blackbox_attack(hardened, X_fraud_test, sample_size=40, retries=3)
    bb_hard_rate = blackbox_evasion_rate(hardened, X_adv_bb_hard, threshold=hardened_threshold)

    status("Saving models...")
    os.makedirs("../models", exist_ok=True)
    joblib.dump(baseline, "../models/baseline_gbm.joblib")
    joblib.dump(hardened, "../models/hardened_gbm.joblib")

    print()
    print(f"{'Metric':<28}{'Baseline':<15}{'Hardened':<15}{'Delta'}")
    print(f"{'Precision':<28}{baseline_metrics['precision']:<15.3f}"
          f"{hardened_metrics['precision']:<15.3f}"
          f"{hardened_metrics['precision'] - baseline_metrics['precision']:+.3f}")
    print(f"{'Recall':<28}{baseline_metrics['recall']:<15.3f}"
          f"{hardened_metrics['recall']:<15.3f}"
          f"{hardened_metrics['recall'] - baseline_metrics['recall']:+.3f}")
    print(f"{'ROC-AUC':<28}{baseline_metrics['roc_auc']:<15.3f}"
          f"{hardened_metrics['roc_auc']:<15.3f}"
          f"{hardened_metrics['roc_auc'] - baseline_metrics['roc_auc']:+.3f}")
    print(f"{'Evasion rate (lower=better)':<28}{pre_harden_evasion:<15.1%}"
          f"{post_harden_evasion:<15.1%}"
          f"{post_harden_evasion - pre_harden_evasion:+.1%}")
    print(f"{'Black-box evasion (ZOO)':<28}{bb_base_rate:<15.1%}"
          f"{bb_hard_rate:<15.1%}"
          f"{bb_hard_rate - bb_base_rate:+.1%}")


if __name__ == "__main__":
    main()