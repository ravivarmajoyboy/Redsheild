"""
RedShield - epsilon sweep.

Runs the PGD attack at increasing perturbation budgets and plots evasion
rate vs. epsilon for both the baseline and hardened models. This is the
chart for the pitch video: a single evasion-rate number invites the
question "at what attacker strength?" - this answers it directly and
shows the hardened model's robustness margin, not just one snapshot.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import joblib

from data import FEATURE_COLUMNS
from baseline_model import load_splits, best_threshold
from surrogate import train_surrogate
from attack import pgd_attack, evasion_success_rate

EPSILONS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
RESULTS_PATH = "/home/claude/redshield/results/epsilon_sweep.json"
PLOT_PATH = "/home/claude/redshield/results/epsilon_sweep.png"


def sweep():
    X_train, X_test, y_train, y_test = load_splits()
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0) + 1e-6

    baseline = joblib.load("/home/claude/redshield/models/baseline_gbm.joblib")
    hardened = joblib.load("/home/claude/redshield/models/hardened_gbm.joblib")

    baseline_t = best_threshold(baseline, X_test, y_test)
    hardened_t = best_threshold(hardened, X_test, y_test)

    surrogate = train_surrogate(baseline, X_train, feature_mean, feature_std)

    fraud_mask = y_test == 1
    X_fraud, y_fraud = X_test[fraud_mask], y_test[fraud_mask]

    baseline_rates, hardened_rates = [], []
    for eps in EPSILONS:
        X_adv = pgd_attack(surrogate, X_fraud, feature_mean, feature_std, epsilon=eps)
        baseline_rates.append(
            evasion_success_rate(baseline, X_adv, y_fraud, threshold=baseline_t))
        hardened_rates.append(
            evasion_success_rate(hardened, X_adv, y_fraud, threshold=hardened_t))
        print(f"epsilon={eps:.2f}  baseline_evasion={baseline_rates[-1]:.1%}  "
              f"hardened_evasion={hardened_rates[-1]:.1%}")

    plt.figure(figsize=(7, 4.5))
    plt.plot(EPSILONS, [r * 100 for r in baseline_rates], marker="o", label="Baseline model")
    plt.plot(EPSILONS, [r * 100 for r in hardened_rates], marker="o", label="Hardened model")
    plt.xlabel("Attacker perturbation budget (epsilon, normalized feature space)")
    plt.ylabel("Evasion rate (%)")
    plt.title("Evasion rate vs. attacker budget: baseline vs. hardened")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)

    import json
    with open(RESULTS_PATH, "w") as f:
        json.dump({
            "epsilons": EPSILONS,
            "baseline_evasion_rate": baseline_rates,
            "hardened_evasion_rate": hardened_rates,
        }, f, indent=2)

    print(f"\nSaved chart -> {PLOT_PATH}")
    print(f"Saved data -> {RESULTS_PATH}")


if __name__ == "__main__":
    sweep()
