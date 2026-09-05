"""
RedShield - hardening step.

Takes the adversarial examples that fooled the baseline GBM, labels them
correctly (fraud=1), mixes them into the training set, and retrains.
This closes the loop: attack finds the blind spot, hardening patches it.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier


def harden_model(X_train, y_train, X_adv_fraud: np.ndarray, seed: int = 42) -> GradientBoostingClassifier:
    y_adv = np.ones(len(X_adv_fraud), dtype=int)  # these are still fraud, just disguised
    X_hardened = np.vstack([X_train, X_adv_fraud])
    y_hardened = np.concatenate([y_train, y_adv])

    clf = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.1,
        random_state=seed,
    )
    # Same inverse-frequency weighting as the baseline, so hardening
    # doesn't get diluted by the original class imbalance.
    neg, pos = np.bincount(y_hardened)
    sample_weight = np.where(y_hardened == 1, neg / pos, 1.0)
    clf.fit(X_hardened, y_hardened, sample_weight=sample_weight)
    return clf
