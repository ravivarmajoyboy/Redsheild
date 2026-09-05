"""
RedShield - differentiable surrogate model.

GradientBoostingClassifier is not differentiable, so gradient-based
evasion attacks can't be run directly against it. Standard approach
(same pattern used against real black-box fraud models): train a
differentiable surrogate (small MLP) to mimic the GBM's decisions,
generate adversarial examples against the surrogate, then test whether
they transfer to fool the real GBM.
"""
import numpy as np
import torch
import torch.nn as nn


class SurrogateNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_surrogate(gbm, X_train: np.ndarray, feature_mean: np.ndarray, feature_std: np.ndarray,
                     epochs: int = 60, lr: float = 1e-3, seed: int = 42,
                     verbose: bool = True) -> SurrogateNet:
    torch.manual_seed(seed)

    # Label the surrogate with the GBM's own soft probabilities (model
    # distillation) - the surrogate only needs to mimic decision boundary,
    # not the true labels.
    soft_labels = gbm.predict_proba(X_train)[:, 1]

    X_norm = (X_train - feature_mean) / feature_std
    X_t = torch.tensor(X_norm, dtype=torch.float32)
    y_t = torch.tensor(soft_labels, dtype=torch.float32)

    net = SurrogateNet(n_features=X_train.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        opt.zero_grad()
        logits = net(X_t)
        loss = loss_fn(logits, y_t)
        loss.backward()
        opt.step()

    # Fidelity check: how well does the surrogate agree with the GBM's hard labels?
    with torch.no_grad():
        surrogate_pred = (torch.sigmoid(net(X_t)) > 0.5).float().numpy()
    gbm_pred = gbm.predict(X_train)
    agreement = (surrogate_pred == gbm_pred).mean()
    if verbose:
        print(f"Surrogate trained. Final loss={loss.item():.4f}  agreement with GBM={agreement:.3f}")

    return net
