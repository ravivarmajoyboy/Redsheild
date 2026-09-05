"""
RedShield - synthetic payment transaction dataset generator.

Generates a tabular fraud/risk dataset that mimics real payment gateway
signals closely enough for the attack surface to be meaningful:
    - amount              (continuous, INR)
    - hour_of_day         (continuous, 0-23)
    - txn_velocity_1h     (continuous, count of txns by same user in last hour)
    - device_change        (binary, 0/1)
    - geo_mismatch          (binary, 0/1 - billing vs IP geo mismatch)
    - merchant_risk_score  (continuous, 0-1, precomputed merchant risk)
    - is_fraud             (label)

Fraud is generated with a nonlinear combination of these features plus
noise, so a simple linear rule can't separate classes perfectly - this
matters later for the attack to have something real to exploit.
"""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "txn_velocity_1h",
    "device_change",
    "geo_mismatch",
    "merchant_risk_score",
]

# Valid ranges per feature - the attack must keep perturbed transactions
# inside these bounds, otherwise they are not realistic transactions.
FEATURE_BOUNDS = {
    "amount": (10.0, 200000.0),
    "hour_of_day": (0.0, 23.0),
    "txn_velocity_1h": (0.0, 30.0),
    "device_change": (0.0, 1.0),
    "geo_mismatch": (0.0, 1.0),
    "merchant_risk_score": (0.0, 1.0),
}


def generate_dataset(n_samples: int = 20000, fraud_rate: float = 0.06, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    amount = rng.lognormal(mean=7.0, sigma=1.1, size=n_samples).clip(*FEATURE_BOUNDS["amount"])
    hour_of_day = rng.uniform(0, 23, size=n_samples)
    txn_velocity_1h = rng.poisson(1.5, size=n_samples).clip(0, 30).astype(float)
    device_change = rng.binomial(1, 0.08, size=n_samples).astype(float)
    geo_mismatch = rng.binomial(1, 0.05, size=n_samples).astype(float)
    merchant_risk_score = rng.beta(2, 8, size=n_samples)

    # Nonlinear fraud score - combination of risk signals with interaction terms.
    z = (
        0.9 * geo_mismatch
        + 0.7 * device_change
        + 0.35 * (txn_velocity_1h > 5).astype(float)
        + 1.1 * merchant_risk_score
        + 0.55 * device_change * geo_mismatch  # interaction: both flags together is much riskier
        + 0.000012 * amount
        + 0.02 * np.sin(hour_of_day / 24 * 2 * np.pi)  # late-night effect
        - 2.6  # bias so base rate is low
        + rng.normal(0, 0.4, size=n_samples)  # noise
    )
    prob_fraud = 1 / (1 + np.exp(-z))

    # Rescale so realized fraud rate is close to target fraud_rate
    threshold = np.quantile(prob_fraud, 1 - fraud_rate)
    is_fraud = (prob_fraud >= threshold).astype(int)

    df = pd.DataFrame(
        {
            "amount": amount,
            "hour_of_day": hour_of_day,
            "txn_velocity_1h": txn_velocity_1h,
            "device_change": device_change,
            "geo_mismatch": geo_mismatch,
            "merchant_risk_score": merchant_risk_score,
            "is_fraud": is_fraud,
        }
    )
    return df


if __name__ == "__main__":
    import os
    df = generate_dataset()
    os.makedirs("../data", exist_ok=True)
    df.to_csv("../data/transactions.csv", index=False)
    print(f"Generated {len(df)} rows, fraud rate = {df['is_fraud'].mean():.4f}")
    print(df.head())