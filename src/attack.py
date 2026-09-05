"""
RedShield - evasion attack module (the "red team" half of the project).

Generates adversarial perturbations against the differentiable surrogate
using FGSM-style gradient steps, iterated (i.e. a basic PGD loop), then
tests whether the perturbed transactions also fool the real GBM
(black-box transfer). Perturbations are clipped per-feature to stay
inside realistic transaction bounds - device_change and geo_mismatch
are binary flags, not continuous, so they are rounded, not perturbed
by fractional amounts. This is the difference between attacking a
tabular fraud model and attacking pixels: continuous vs categorical
features need different perturbation logic.
"""
import numpy as np
import torch

from data import FEATURE_COLUMNS, FEATURE_BOUNDS

# Which features are attacker-controllable via continuous perturbation
# vs binary flip. In a real system geo_mismatch / device_change are
# derived signals an attacker manipulates indirectly (e.g. spoofing
# device fingerprint) - we model that as a binary flip with a cost,
# not a free continuous perturbation.
CONTINUOUS_IDX = [FEATURE_COLUMNS.index(f) for f in
                   ["amount", "hour_of_day", "txn_velocity_1h", "merchant_risk_score"]]
BINARY_IDX = [FEATURE_COLUMNS.index(f) for f in ["device_change", "geo_mismatch"]]


def pgd_attack(net, X: np.ndarray, feature_mean: np.ndarray, feature_std: np.ndarray,
                epsilon: float = 0.35, steps: int = 25, step_size: float = 0.04,
                seed: int = 42) -> np.ndarray:
    """
    Iterative gradient attack (PGD-style) against the surrogate, run only
    on the fraud-labeled rows (attacker wants fraud predicted as legit).
    Perturbation budget epsilon is in *normalized* feature space so it
    applies fairly across features of different scale.
    """
    torch.manual_seed(seed)
    X_norm = (X - feature_mean) / feature_std
    X_adv = torch.tensor(X_norm, dtype=torch.float32, requires_grad=True)
    original = X_adv.detach().clone()

    for _ in range(steps):
        logits = net(X_adv)
        # Attacker wants the surrogate's fraud logit pushed DOWN (predict legit).
        loss = logits.sum()
        grad = torch.autograd.grad(loss, X_adv)[0]

        with torch.no_grad():
            # Only perturb continuous features; binary features handled separately below.
            step = torch.zeros_like(X_adv)
            step[:, CONTINUOUS_IDX] = -step_size * grad[:, CONTINUOUS_IDX].sign()
            X_adv_new = X_adv + step
            # Project back into epsilon-ball around the original point.
            delta = torch.clamp(X_adv_new - original, -epsilon, epsilon)
            X_adv.data = original + delta
        X_adv.requires_grad_(True)

    X_adv_norm = X_adv.detach().numpy()
    X_adv_raw = X_adv_norm * feature_std + feature_mean

    # Enforce real-world bounds per feature (can't have negative amount, hour > 23, etc).
    for i, col in enumerate(FEATURE_COLUMNS):
        lo, hi = FEATURE_BOUNDS[col]
        X_adv_raw[:, i] = np.clip(X_adv_raw[:, i], lo, hi)

    # Binary features: leave as-is by default (0 extra cost attack). A
    # stronger attacker variant flips them; kept separate so the "cost"
    # of manipulating device/geo signals is explicit, not free.
    for i in BINARY_IDX:
        X_adv_raw[:, i] = X[:, i]

    return X_adv_raw


def evasion_success_rate(clf, X_adv: np.ndarray, y_true_fraud: np.ndarray,
                          threshold: float = 0.5) -> float:
    """Fraction of true-fraud rows that the real GBM now misclassifies as legit,
    using the SAME tuned decision threshold as the rest of the pipeline
    (clf.predict() alone would silently use 0.5, inconsistent with training)."""
    proba = clf.predict_proba(X_adv)[:, 1]
    preds = (proba >= threshold).astype(int)
    evaded = (preds == 0) & (y_true_fraud == 1)
    return evaded.sum() / max((y_true_fraud == 1).sum(), 1)
