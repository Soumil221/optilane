"""End-to-end pipeline: load data → train → evaluate → demo inference.

Usage
-----
    python -m src.pipeline                  # default run
    python -m src.pipeline --json /path/to/Intersection_camera.json
    python -m src.pipeline --skip-mlp       # XGBoost only
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.dataset import SynTraCDataset


def run_pipeline(
    json_path: str = "Intersection_camera.json",
    test_size: float = 0.2,
    train_xgb: bool = True,
    train_mlp: bool = True,
    save_plots: bool = True,
    output_dir: str = "models",
) -> dict:
    """Execute the full traffic-signal prediction pipeline.

    Steps
    -----
    1. Load SynTraC dataset and print summary statistics.
    2. Build 8-d feature vectors and optimal-phase targets.
    3. Split into stratified train/test sets.
    4. Train an **XGBoost** classifier.
    5. Train a **PyTorch SmallMLP** for comparison.
    6. Evaluate both models (accuracy, confusion matrix, queue simulation).
    7. Save models to ``output_dir/``.
    8. Run a short inference demo.

    Returns
    -------
    dict with keys ``xgb_model``, ``mlp_model``, ``xgb_metrics``,
    ``mlp_metrics``, ``simulation``.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # ── 1. Dataset ──────────────────────────────────────────────
    print("\n" + "=" * 56)
    print("  Step 1: Loading SynTraC Dataset")
    print("=" * 56)
    if not os.path.exists(json_path):
        print(f"  [WARN] {json_path} not found; will download from HF.")
    ds = SynTraCDataset(json_path)
    stats = ds.summary_stats()
    results["dataset_stats"] = stats

    # ── 2 / 3. Feature vectors & split ──────────────────────────
    print("\n" + "=" * 56)
    print("  Step 2: Building feature vectors & train/test split")
    print("=" * 56)
    X_train, X_test, y_train, y_test, train_ts, test_ts = ds.build_dataset(
        test_size=test_size, return_timesteps=True,
    )
    print(f"  Training samples:   {len(X_train)}")
    print(f"  Test samples:       {len(X_test)}")
    print(f"  Feature dimension:  {X_train.shape[1]}")
    print(f"  Class distribution (train): "
          f"{dict(zip(*np.unique(y_train, return_counts=True)))}")

    # ── 4. XGBoost ──────────────────────────────────────────────
    xgb_model = None
    if train_xgb:
        print("\n" + "=" * 56)
        print("  Step 3: Training XGBoost")
        print("=" * 56)
        from src.train_model import (
            train_xgboost,
            full_evaluation as evaluate,
            FEATURE_NAMES,
            plot_feature_importance,
            plot_confusion_matrix,
        )

        t0 = time.time()
        xgb_model, xgb_metrics = train_xgboost(
            X_train, y_train, X_test, y_test,
            save_path=os.path.join(output_dir, "signal_xgb.json"),
        )
        t_xgb = time.time() - t0
        print(f"  Training time: {t_xgb:.1f}s")

        # Evaluate
        print("\n" + "=" * 56)
        print("  Step 4: Evaluating XGBoost")
        print("=" * 56)
        xgb_eval = evaluate(
            xgb_model, X_test, y_test,
            model_name="XGBoost",
            ds=ds,
            test_timesteps=test_ts,
            feature_names=FEATURE_NAMES,
            output_dir=output_dir,
        )
        results["xgb_metrics"] = xgb_eval["metrics"]
        results["xgb_simulation"] = xgb_eval["simulation"]
        results["xgb_model"] = xgb_model
    else:
        print("\n  [SKIP] XGBoost training skipped.")

    # ── 5. PyTorch MLP ──────────────────────────────────────────
    mlp_model = None
    if train_mlp:
        print("\n" + "=" * 56)
        print("  Step 5: Training PyTorch MLP")
        print("=" * 56)
        try:
            from src.train_model import (
                train_mlp_pytorch,
                full_evaluation as evaluate,
                plot_training_history,
                FEATURE_NAMES,
            )

            t0 = time.time()
            mlp_model, mlp_metrics, history = train_mlp_pytorch(
                X_train, y_train, X_test, y_test,
                epochs=100,
                patience=15,
                save_path=os.path.join(output_dir, "signal_mlp.pt"),
            )
            t_mlp = time.time() - t0
            print(f"  Training time: {t_mlp:.1f}s")

            if save_plots:
                plot_training_history(
                    history,
                    os.path.join(output_dir, "mlp_training_curves.png"),
                )

            print("\n" + "=" * 56)
            print("  Step 6: Evaluating PyTorch MLP")
            print("=" * 56)
            mlp_eval = evaluate(
                mlp_model, X_test, y_test,
                model_name="MLP",
                ds=ds,
                test_timesteps=test_ts,
                feature_names=FEATURE_NAMES,
                output_dir=output_dir,
            )
            results["mlp_metrics"] = mlp_eval["metrics"]
            results["mlp_simulation"] = mlp_eval["simulation"]
            results["mlp_model"] = mlp_model
            results["mlp_history"] = history
        except ImportError:
            print("  [SKIP] PyTorch not available.")
    else:
        print("\n  [SKIP] MLP training skipped.")

    # ── 7. Comparison table ─────────────────────────────────────
    print("\n" + "=" * 56)
    print("  Summary — Model Comparison")
    print("=" * 56)
    print(f"  {'Metric':<35}  {'XGBoost':>10}  {'MLP':>10}")
    print("  " + "-" * 57)

    if train_xgb:
        acc_xgb = xgb_eval["metrics"]["accuracy"]
        eff_xgb = xgb_eval["simulation"].get("queue_reduction_efficiency", 0)
        print(f"  {'Test Accuracy':<35}  {acc_xgb:>10.4f}", end="")
        if train_mlp:
            print(f"  {mlp_eval['metrics']['accuracy']:>10.4f}")
        else:
            print()
        print(f"  {'Queue Reduction Efficiency':<35}  {eff_xgb:>10.4f}", end="")
        if train_mlp:
            print(f"  {mlp_eval['simulation']['queue_reduction_efficiency']:>10.4f}")
        else:
            print()
    print("  " + "-" * 57)

    # ── 8. Inference demo ───────────────────────────────────────
    print("\n" + "=" * 56)
    print("  Step 7: Inference Demo (3 random test samples)")
    print("=" * 56)
    model_path = os.path.join(
        output_dir,
        "signal_xgb.json" if train_xgb else "signal_mlp.pt",
    )
    try:
        from src.predict import TrafficSignalPredictor

        predictor = TrafficSignalPredictor(model_path)
        rng = np.random.RandomState(42)

        for i in range(3):
            idx = rng.randint(len(test_ts))
            ts = test_ts[idx]
            fv = X_test[idx]
            true_p = y_test[idx]
            pred_p = predictor.predict(fv)
            q = ds.get_queue_lengths(ts)

            print(f"\n  Sample {i+1}: ts={ts}")
            print(f"    Feature vector: [{int(fv[0])}, {int(fv[1])}, "
                  f"{int(fv[2])}, {int(fv[3])}, {int(fv[4])}, "
                  f"{fv[5]:.0f}, {fv[6]:.4f}, {int(fv[7])}]")
            print(f"    Queue lengths  [N,S,E,W]: {q.tolist()}")
            print(f"    True phase:     {true_p}  "
                  f"(most congested: {['N','S','E','W'][int(np.argmax(q))]})")
            print(f"    Predicted phase: {pred_p}")
            print(f"    {'✓ CORRECT' if pred_p == true_p else '✗ INCORRECT'}")
    except Exception as e:
        print(f"  [WARN] Inference demo failed: {e}")

    print("\n" + "=" * 56)
    print("  Pipeline complete.")
    print(f"  Models saved to: {output_dir}/")
    print("=" * 56)

    return results


# ═════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Traffic Signal Controller — full pipeline"
    )
    parser.add_argument(
        "--json", default="Intersection_camera.json",
        help="Path to SynTraC Intersection_camera.json",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of data for testing (default: 0.2)",
    )
    parser.add_argument(
        "--skip-mlp", action="store_true",
        help="Skip PyTorch MLP training",
    )
    parser.add_argument(
        "--output-dir", default="models",
        help="Directory for saving models and plots",
    )
    args = parser.parse_args()

    run_pipeline(
        json_path=args.json,
        test_size=args.test_size,
        train_xgb=True,
        train_mlp=not args.skip_mlp,
        output_dir=args.output_dir,
    )
