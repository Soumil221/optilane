import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── optional backends ───────────────────────────────────────────

_XGB_AVAILABLE = False
_TORCH_AVAILABLE = False

try:
    import xgboost as xgb

    _XGB_AVAILABLE = True
except ImportError:
    pass

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    _TORCH_AVAILABLE = True
except ImportError:
    pass

# ── constants ───────────────────────────────────────────────────

PHASE_TO_CAMERA = {0: "A", 1: "B", 2: "C", 3: "D"}
CAMERAS = ["A", "B", "C", "D"]

FEATURE_NAMES = [
    "north_veh",
    "south_veh",
    "east_veh",
    "west_veh",
    "total_veh",
    "avg_box_area",
    "occupied_ratio",
    "current_phase",
]

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


# ═════════════════════════════════════════════════════════════════
#  XGBoost
# ═════════════════════════════════════════════════════════════════


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: Optional[dict] = None,
    save_path: str = "models/signal_xgb.json",
) -> Tuple[object, dict]:
    """Train an XGBoost classifier and return ``(model, metrics)``.

    Default hyper-parameters are tuned for a 4-class traffic-signal
    prediction task on ~13k training samples.
    """
    if not _XGB_AVAILABLE:
        raise ImportError("xgboost is not installed.  Run: pip install xgboost")

    defaults = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "multi:softprob",
        "num_class": 4,
        "eval_metric": ["mlogloss", "merror"],
        "early_stopping_rounds": 30,
        "random_state": 42,
        "verbosity": 0,
    }
    if params:
        defaults.update(params)

    early_stop = defaults.pop("early_stopping_rounds")

    model = xgb.XGBClassifier(**defaults)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test)
    metrics = _compute_metrics(y_test, y_pred)

    # store training metadata
    metrics["best_iteration"] = getattr(model, "best_iteration", None)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    model.save_model(save_path)
    # also export sklearn-compatible format
    metrics["model_path"] = save_path

    return model, metrics


# ═════════════════════════════════════════════════════════════════
#  PyTorch MLP
# ═════════════════════════════════════════════════════════════════


class SmallMLP(nn.Module):
    """3-hidden-layer MLP for 4-class traffic-signal prediction.

    Architecture: 8 → 64 → ReLU → Dropout → 64 → ReLU → Dropout → 32 → ReLU → 4
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dims: List[int] = (64, 64, 32),
        output_dim: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        """sklearn-compatible prediction for evaluation convenience.

        If a ``.scaler`` (``StandardScaler``) is attached, it is applied
        to *X* before inference — this is set automatically by
        ``train_mlp_pytorch``.
        """
        X_in = X.astype(np.float32)
        if hasattr(self, "scaler") and self.scaler is not None:
            X_in = self.scaler.transform(X_in).astype(np.float32)
        device = next(self.parameters()).device
        X_t = torch.from_numpy(X_in).to(device)
        logits = self(X_t)
        return logits.argmax(dim=1).cpu().numpy()


def train_mlp_pytorch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden_dims: List[int] = (64, 64, 32),
    epochs: int = 200,
    lr: float = 0.001,
    batch_size: int = 64,
    patience: int = 20,
    save_path: str = "models/signal_mlp.pt",
) -> Tuple[nn.Module, dict]:
    """Train a small PyTorch MLP and return ``(model, metrics)``.

    Features are standardised with ``StandardScaler`` fitted on the
    training set; the scaler is saved alongside the model weights.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is not installed.  Run: pip install torch"
        )

    # normalise
    scaler = StandardScaler()
    X_train_n = scaler.fit_transform(X_train).astype(np.float32)
    X_test_n = scaler.transform(X_test).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_train_n), torch.from_numpy(y_train)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test_n), torch.from_numpy(y_test)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallMLP(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        output_dim=4,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10,
    )

    history = {"train_loss": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    best_state = None
    stall = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
        train_loss /= len(train_ds)
        history["train_loss"].append(train_loss)

        # eval
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for Xb, yb in test_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits = model(Xb)
                loss = criterion(logits, yb)
                test_loss += loss.item() * Xb.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        test_loss /= len(test_ds)
        acc = correct / total
        history["test_loss"].append(test_loss)
        history["test_acc"].append(acc)

        scheduler.step(test_loss)

        if acc > best_acc:
            best_acc = acc
            best_state = {
                "model_state": model.state_dict(),
                "scaler": scaler,
                "hidden_dims": hidden_dims,
            }
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                print(f"  Early stop at epoch {epoch} (best acc={best_acc:.4f})")
                break

    # restore best state  and attach scaler
    model.load_state_dict(best_state["model_state"])
    model.scaler = best_state["scaler"]

    # final predictions
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test_n).to(device)
        logits = model(X_test_t)
        all_preds = logits.argmax(dim=1).cpu().numpy()
        all_true = y_test

    metrics = _compute_metrics(all_true, all_preds)
    metrics["best_val_acc"] = best_acc

    # save
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(best_state, save_path)
    metrics["model_path"] = save_path

    return model, metrics, history


# ═════════════════════════════════════════════════════════════════
#  Evaluation helpers
# ═════════════════════════════════════════════════════════════════


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=[f"Phase {i}" for i in range(4)],
            output_dict=True, zero_division=0,
        ),
    }


def print_metrics(metrics: dict, model_name: str = "Model") -> None:
    """Pretty-print evaluation metrics."""
    print(f"\n  ── {model_name} ──")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"\n  Confusion matrix:")
    cm = np.array(metrics["confusion_matrix"])
    print(f"         Pred 0  Pred 1  Pred 2  Pred 3")
    for i, row in enumerate(cm):
        print(f"  True {i}:  {row[0]:6d}  {row[1]:6d}  {row[2]:6d}  {row[3]:6d}")
    print(f"\n  Per-class F1:")
    for i in range(4):
        f1 = metrics["classification_report"][f"Phase {i}"]["f1-score"]
        print(f"    Phase {i}:  {f1:.4f}")


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Plot and optionally save a confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels([f"Phase {i}" for i in range(4)])
    ax.set_yticklabels([f"Phase {i}" for i in range(4)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved confusion matrix to {save_path}")
    plt.close(fig)


def plot_feature_importance(
    model: object,
    feature_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot XGBoost feature importance (gain-based)."""
    if not _XGB_AVAILABLE:
        return
    importances = model.feature_importances_
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(len(importances))]
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(importances)), importances[indices], color="steelblue")
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=30, ha="right")
    ax.set_ylabel("Importance (gain)")
    ax.set_title("Feature Importance")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved feature importance to {save_path}")
    plt.close(fig)


def plot_training_history(
    history: dict,
    save_path: Optional[str] = None,
) -> None:
    """Plot MLP training curves (loss + accuracy)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["test_loss"], label="Test")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["test_acc"], label="Test accuracy", color="green")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved training curves to {save_path}")
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════
#  Queue reduction simulation
# ═════════════════════════════════════════════════════════════════


def simulate_queue_reduction(
    model: object,
    X_test: np.ndarray,
    ds: "SynTraCDataset",
    test_timesteps: List[str],
    model_name: str = "Model",
) -> dict:
    """Simulate traffic-signal performance by comparing queue lengths
    served under the model's predictions vs. optimal vs. worst-case.

    For each test sample:
      * **optimal phase** — serves the most congested direction
      * **predicted phase** — what the model picks
      * **worst phase** — serves the *least* congested direction

    ``efficiency = (predicted_queue_served − worst_queue_served)
                  / (optimal_queue_served − worst_queue_served)``

    Returns a dict with aggregate results.
    """
    from src.dataset import SynTraCDataset as _DS

    queues_served = {"optimal": [], "predicted": [], "worst": []}

    for i, ts in enumerate(test_timesteps):
        q = ds.get_queue_lengths(ts)  # [q_A, q_B, q_C, q_D]

        optimal_p = ds.compute_optimal_phase(ts)
        worst_p = int(np.argmin(q))
        predicted_p = model.predict(X_test[i : i + 1])[0]

        queues_served["optimal"].append(int(q[optimal_p]))
        queues_served["predicted"].append(int(q[predicted_p]))
        queues_served["worst"].append(int(q[worst_p]))

    opt = np.mean(queues_served["optimal"])
    pred = np.mean(queues_served["predicted"])
    worst = np.mean(queues_served["worst"])

    # efficiency: how much of the gap between worst and optimal does the model
    # achieve?  Clamp to [0, 1] to avoid edge cases.
    if opt - worst > 1e-8:
        efficiency = (pred - worst) / (opt - worst)
        efficiency = float(np.clip(efficiency, 0.0, 1.0))
    else:
        efficiency = 1.0

    results = {
        "avg_queue_served_optimal": float(opt),
        "avg_queue_served_predicted": float(pred),
        "avg_queue_served_worst": float(worst),
        "queue_reduction_efficiency": efficiency,
    }

    print(f"\n  ── {model_name} — Queue Reduction Simulation ──")
    print(f"  Avg queue served — optimal:    {opt:.2f}")
    print(f"  Avg queue served — predicted:  {pred:.2f}")
    print(f"  Avg queue served — worst:      {worst:.2f}")
    print(f"  Queue reduction efficiency:    {efficiency:.4f}")

    return results


# ═════════════════════════════════════════════════════════════════
#  Full evaluation convenience
# ═════════════════════════════════════════════════════════════════


def full_evaluation(
    model: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
    ds: Optional["SynTraCDataset"] = None,
    test_timesteps: Optional[List[str]] = None,
    feature_names: Optional[List[str]] = None,
    output_dir: str = "models",
) -> dict:
    """Run all evaluation steps and return aggregated results."""
    os.makedirs(output_dir, exist_ok=True)
    if feature_names is None:
        feature_names = FEATURE_NAMES

    y_pred = model.predict(X_test)
    metrics = _compute_metrics(y_test, y_pred)

    print_metrics(metrics, model_name)

    # confusion matrix plot
    cm_path = os.path.join(output_dir, f"{model_name.lower().replace(' ', '_')}_cm.png")
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), cm_path)

    # feature importance (XGBoost only)
    if hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
        fi_path = os.path.join(output_dir, f"{model_name.lower().replace(' ', '_')}_feature_importance.png")
        plot_feature_importance(model, feature_names, fi_path)

    # queue simulation
    sim_results = {}
    if ds is not None and test_timesteps is not None:
        sim_results = simulate_queue_reduction(model, X_test, ds, test_timesteps, model_name)

    return {"metrics": metrics, "simulation": sim_results}
