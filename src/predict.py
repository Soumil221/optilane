import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src.features import (
    build_feature_vector,
    FEATURE_NAMES,
    IMAGE_W,
    IMAGE_H,
)


# ── lazy imports (only when needed) ─────────────────────────────


def _load_xgboost(path: str):
    import xgboost as xgb

    model = xgb.XGBClassifier()
    model.load_model(path)
    return model


def _load_mlp(path: str):
    import torch

    from src.train_model import SmallMLP

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SmallMLP(
        input_dim=8,
        hidden_dims=ckpt.get("hidden_dims", [64, 64, 32]),
        output_dim=4,
    )
    model.load_state_dict(ckpt["model_state"])
    model.scaler = ckpt.get("scaler", None)
    model.eval()
    return model


# ═════════════════════════════════════════════════════════════════


class TrafficSignalPredictor:
    """Load a trained model and predict the optimal traffic-signal phase
    from either a pre-computed feature vector or raw camera detections.

    Parameters
    ----------
    model_path : str
        Path to the saved model file.
        * ``.json`` → XGBoost  (``XGBClassifier.save_model``)
        * ``.pt``   → PyTorch ``SmallMLP`` checkpoint
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model_type = self._infer_type(model_path)

        if self.model_type == "xgboost":
            self.model = _load_xgboost(model_path)
        elif self.model_type == "mlp":
            self.model = _load_mlp(model_path)
        else:
            raise ValueError(
                f"Unknown model type for {model_path} "
                f"(inferred '{self.model_type}')"
            )

    # ── public API ──────────────────────────────────────────────

    def predict(self, feature_vector: np.ndarray) -> int:
        """Predict optimal phase (0-3) from a single 8-d feature vector.

        Parameters
        ----------
        feature_vector : ndarray of shape ``(8,)``
            ``[n, s, e, w, total, avg_area, occ_ratio, current_phase]``

        Returns
        -------
        int
            Predicted phase index (0-3).
        """
        fv = np.atleast_2d(feature_vector).astype(np.float32)
        return int(self.model.predict(fv)[0])

    def predict_from_detections(
        self,
        camera_detections: Dict[str, List[dict]],
        current_phase: int,
        image_size: Tuple[int, int] = (IMAGE_W, IMAGE_H),
    ) -> dict:
        """Convenience: build feature vector from raw detections then
        predict.

        Parameters
        ----------
        camera_detections :
            ``{"A": [{"x1":..,"y1":..,"x2":..,"y2":..}, ...],
               "B": [...], "C": [...], "D": [...]}``
        current_phase : int
            Current signal phase (0-3) or -1.
        image_size : tuple
            ``(width, height)`` of a single camera image.

        Returns
        -------
        dict with keys:
            * ``predicted_phase`` — int (0-3)
            * ``confidence`` — dict of class probabilities (XGBoost) or
              softmax scores (MLP)
            * ``feature_vector`` — list of 8 floats
        """
        fv = build_feature_vector(camera_detections, current_phase, image_size)
        phase = self.predict(fv)

        result = {
            "predicted_phase": phase,
            "feature_vector": fv.tolist(),
        }

        # confidence / probabilities
        fv_2d = fv.reshape(1, -1)
        if self.model_type == "xgboost" and hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(fv_2d)[0]
            result["confidence"] = {
                f"phase_{i}": float(probs[i]) for i in range(len(probs))
            }
        elif self.model_type == "mlp":
            import torch

            device = next(self.model.parameters()).device
            X_t = torch.from_numpy(fv_2d).to(device)
            with torch.no_grad():
                logits = self.model(X_t)
                probs = torch.softmax(logits, dim=1)[0]
            result["confidence"] = {
                f"phase_{i}": float(probs[i]) for i in range(len(probs))
            }

        return result

    # ── helpers ─────────────────────────────────────────────────

    @staticmethod
    def _infer_type(path: str) -> str:
        ext = Path(path).suffix.lower()
        if ext == ".json" or ext == ".ubj":
            return "xgboost"
        elif ext == ".pt" or ext == ".pth":
            return "mlp"
        return ext.lstrip(".")  # fallback


# ═════════════════════════════════════════════════════════════════
#  CLI entry point
# ═════════════════════════════════════════════════════════════════


def demo_predict(
    model_path: str = "models/signal_xgb.json",
    n_samples: int = 5,
) -> None:
    """Load a trained model and run inference on random test samples
    from ``SynTraCDataset``, printing results."""
    try:
        from src.dataset import SynTraCDataset
        import json
    except ImportError:
        return

    ds = SynTraCDataset()
    _, X_test, _, y_test, _, test_ts = ds.build_dataset(
        test_size=0.2, return_timesteps=True
    )

    predictor = TrafficSignalPredictor(model_path)

    print("=" * 56)
    print(f"  Demo: {Path(model_path).name}")
    print("=" * 56)
    print(f"  {'ts':>5}  {'true':>4}  {'pred':>4}  {'conf':>20}  {'fv_snippet':>30}")
    print("  " + "-" * 70)

    for i in range(min(n_samples, len(test_ts))):
        ts = test_ts[i]
        fv = X_test[i]
        true_p = y_test[i]

        result = predictor.predict_from_detections(
            {cam: [] for cam in ["A", "B", "C", "D"]},
            current_phase=int(fv[7]),
        )
        # Re-predict with proper fv
        pred_p = predictor.predict(fv)
        conf = result.get("confidence", {})
        conf_str = f"p{pred_p}:{conf.get(f'phase_{pred_p}', 0):.3f}"
        fv_str = f"[{int(fv[0])},{int(fv[1])},{int(fv[2])},{int(fv[3])}]"

        print(f"  {ts:>5}  {true_p:>4}  {pred_p:>4}  {conf_str:>20}  {fv_str:>30}")

    print("=" * 56)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Traffic Signal Predictor — inference demo"
    )
    parser.add_argument(
        "--model", default="models/signal_xgb.json",
        help="Path to trained model (.json or .pt)"
    )
    parser.add_argument(
        "--samples", type=int, default=5,
        help="Number of test samples to show"
    )
    args = parser.parse_args()
    demo_predict(args.model, args.samples)
