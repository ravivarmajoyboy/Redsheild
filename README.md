# REDSHEILD: Adversarially-Hardened AI Risk Engine

> Every AI risk model has blind spots. RedShield finds its own before fraudsters do.

## The problem

Most AI fraud/risk models are trained once, validated on a held-out test
set, and deployed as-is. Nobody checks whether the model survives contact
with an *adaptive* attacker — someone actively probing it for weaknesses,
the way real fraud rings operate against production systems. A model can
post 90%+ accuracy on paper and still let the majority of fraud through
once an attacker starts making small, realistic tweaks to a transaction.

RedShield closes that gap. It ships a fraud classifier with its own
red-team module built in: two independent attacks probe the model for
blind spots, and whatever they find gets fed back into retraining —
so the model hardens against its own weaknesses before deployment,
not after a real fraud campaign already exploited them.

## What it does

```
1. Train a baseline fraud classifier (GradientBoostingClassifier)
2. Train a differentiable surrogate (small MLP) that mimics the classifier's
   decision boundary — needed because gradient attacks require a
   differentiable model, and GBMs aren't one
3. Run a PGD-style evasion attack against the surrogate, bounded per-feature
   to stay inside realistic transaction ranges, then test whether it
   transfers to fool the real classifier
4. Harden: label the discovered adversarial examples correctly and retrain
   the classifier on original data + adversarial data
5. Re-run the SAME attack against the hardened model, measure the drop
6. Run a SECOND, independent attack — ZOO, a black-box method that only
   queries predict_proba(), no surrogate or gradient access assumed —
   against both models, to check whether robustness generalizes across
   attack types or only against the one it was hardened on
```

## Results

*(synthetic transaction data, 20k rows, ~6% fraud rate — see [Honest limitations](#honest-limitations) below)*

| Metric | Baseline | Hardened | Delta |
|---|---:|---:|---:|
| Precision | 0.415 | 0.439 | +0.024 |
| Recall | 0.680 | 0.603 | -0.077 |
| ROC-AUC | 0.903 | 0.908 | +0.005 |
| **Evasion rate — PGD attack** (lower=better) | **70.0%** | **8.7%** | **-61.3%** |
| **Evasion rate — black-box ZOO attack** | **95-100%** | **55-62%** | **~-40%** |

**The headline:** hardening cuts PGD evasion from 70% to under 9% — for a
~7-point recall cost, an honest and tunable tradeoff of adversarial training.

**The finding worth taking seriously:** hardening against one attack does
**not** fully transfer to a different attack. The independent black-box
attack (ZOO) still evades the hardened model roughly half the time, even
though it barely touches the PGD-hardened model's blind spot. This is a
well-documented property of adversarial defenses — robustness against a
known attack doesn't generalize to an unknown one — and RedShield surfaces
it directly instead of hiding behind a single flattering number.

*(Exact numbers vary slightly run to run due to floating-point/library
differences — the direction and magnitude of the effect is consistent.)*

## Repo structure

```
src/
  data.py              synthetic transaction dataset generator
  baseline_model.py    baseline GBM classifier, threshold tuning, evaluation
  surrogate.py         differentiable surrogate for the gradient-based attack
  attack.py            PGD evasion attack (white-box, surrogate-transfer)
  attack_blackbox.py   ZOO evasion attack (black-box, query-only, no surrogate)
  harden.py            adversarial retraining
  epsilon_sweep.py     evasion rate vs. attacker budget, plotted
  explain.py           SHAP-based audit trail for individual predictions
  interactive.py       type in a transaction, see a live verdict + explanation + evasion attempt
  main.py              end-to-end pipeline — run this first
models/                saved baseline_gbm.joblib / hardened_gbm.joblib (generated, gitignored)
data/                  generated transactions.csv (generated, gitignored)
results/               metrics, charts, audit trail (generated, gitignored)
requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
cd src
python main.py              # train, attack, harden, re-attack — prints the results table
python interactive.py       # type in a transaction, see a live model verdict + explanation
python epsilon_sweep.py     # evasion rate vs. attacker budget, saved as a chart
python explain.py           # SHAP audit trail for individual predictions
```

`main.py` must run first — the other three load the models it saves.

### Try the interactive demo with this transaction
Guaranteed to get flagged and demonstrate a successful evasion:
```
amount: 5540
hour_of_day: 4.59
txn_velocity_1h: 7.54
device_change: 0
geo_mismatch: 0
merchant_risk_score: 0.16
```

## The audit trail

A fraud score alone isn't useful to a risk team — they need to know *why*.
Every prediction from the hardened model comes with a SHAP-based
breakdown showing which features drove the decision and by how much
(`explain.py`, or live per-transaction via `interactive.py`). This is the
explanation a chargeback response or compliance review would actually cite.

## What's synthetic vs. what would change with real data

`data.py` generates a nonlinear synthetic fraud signal with realistic
feature interactions (device change + geo mismatch compounding risk,
late-night effects, etc.) so the attack has a genuine nonlinear boundary
to exploit — not a trivial linear one. Swapping in real transaction data
only requires matching the column schema in `FEATURE_COLUMNS` /
`FEATURE_BOUNDS`; the rest of the pipeline is data-agnostic.

## Honest limitations

- **Synthetic data.** Real transaction distributions would need the
  hardening loop re-validated before any production use.
- **Recall regression after hardening.** Adversarial training trades some
  clean-data recall for evasion robustness (~7-point drop here) — a known,
  tunable cost, not an oversight.
- **Robustness doesn't fully transfer across attack types.** See the
  black-box ZOO result above — this is the single most important caveat
  in the whole project, and the reason "we hardened the model" should
  never be read as "the model is now unbeatable."
- **Binary signals** (`device_change`, `geo_mismatch`) aren't perturbed by
  either attack — flipping them models a different, higher-cost attacker
  capability (device/location spoofing) that's out of scope here.
- **The ZOO attack has run-to-run randomness** (it estimates gradients via
  random sampling) — `attack_blackbox.py` retries automatically when a
  single query doesn't find a perturbation, mirroring how real adversarial
  probing isn't a one-shot guarantee either.

## Why this is defense-relevant, not an attack demo

The attack modules exist to generate the training signal and the
evidence report that make the defender better and its limits known — not
to be used offensively. What a risk team actually walks away with is the
hardened classifier, the before/after evasion numbers, and an honest
account of where robustness does and doesn't hold.
