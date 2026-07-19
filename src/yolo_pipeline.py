"""End-to-end YOLO-based training pipeline.

Trains XGBoost and PyTorch MLP classifiers on feature vectors
derived from YOLOv8 detections instead of ground-truth labels.

Usage
-----
    python -m src.yolo_pipeline                        # defaults
    python -m src.yolo_pipeline --json /path/to/Intersection_camera.json
    python -m src.yolo_pipeline --skip-mlp             # XGBoost only
    python -m src.yolo_pipeline --cache-results off    # don't persist YOLO results
    python -m src.yolo_pipeline --upload-gdrive        # copy outputs to Google Drive

Colab
-----
    # 1. Commit & push these files to your git repo first (run locally):
    #    git add src/yolo_*.py requirements.txt
    #    git commit -m "add YOLO pipeline"
    #    git push

    # 2. Then run in Colab:
    #    !git clone <your-repo-url> && cd bda
    #    !pip install -q ultralytics xgboost torch scikit-learn opencv-python matplotlib tqdm
    #    !python -m src.yolo_pipeline --upload-gdrive --gdrive-folder bda_models

    # The pipeline auto-mounts Google Drive, runs YOLO inference + training,
    # and copies models/plots/cache to your Drive so they survive session restarts.
"""

import argparse
import glob
import os
import shutil
import time
from datetime import datetime

import numpy as np

from src.yolo_dataset import YoloDataset


# ── Google Drive helpers ────────────────────────────────────────


def _upload_to_gdrive(
    output_dir: str,
    gdrive_folder: str,
    cache_results: str,
    pipeline_results: dict,
    heartbeat,
) -> None:
    """Copy outputs to Google Drive (or a local path if not in Colab)."""
    try:
        from google.colab import drive

        in_colab = True
        drive.mount("/content/drive")
        base = f"/content/drive/MyDrive/{gdrive_folder}"
    except ImportError:
        in_colab = False
        base = gdrive_folder

    os.makedirs(base, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Copy model files + plots
    for pattern in ("yolo_*", "*.png", "*.csv"):
        for fpath in glob.glob(os.path.join(output_dir, pattern)):
            shutil.copy2(fpath, base)
            if in_colab:
                pass  # suppress per-file noise

    # Copy YOLO detection cache if it exists
    if cache_results != "off" and os.path.exists(cache_results):
        shutil.copy2(cache_results, os.path.join(base, f"{timestamp}_{cache_results}"))

    # Save a run summary
    summary_path = os.path.join(base, f"run_summary_{timestamp}.txt")
    with open(summary_path, "w") as f:
        f.write(f"Pipeline run: {datetime.now()}\n")
        f.write(f"Output dir:   {output_dir}\n")
        f.write(f"Cache file:   {cache_results}\n")
        if "xgb_metrics" in pipeline_results:
            m = pipeline_results["xgb_metrics"]
            f.write(f"XGBoost acc:  {m.get('accuracy', 'N/A')}\n")
        if "mlp_metrics" in pipeline_results:
            m = pipeline_results["mlp_metrics"]
            f.write(f"MLP acc:      {m.get('accuracy', 'N/A')}\n")
        if "xgb_simulation" in pipeline_results:
            f.write(f"Queue eff:    {pipeline_results['xgb_simulation'].get('queue_reduction_efficiency', 'N/A')}\n")

    location = f"Google Drive (MyDrive/{gdrive_folder})" if in_colab else base
    print(f"\n  Uploaded outputs to {location}")
    print(f"  Files: {', '.join(os.listdir(base))}")


# ═════════════════════════════════════════════════════════════════


def run_pipeline(
    json_path: str = "Intersection_camera.json",
    img_cache_dir: str = "yolo_images",
    yolo_model: str = "yolov8n.pt",
    cache_results: str = "yolo_detection_results.json",
    test_size: float = 0.2,
    train_xgb: bool = True,
    train_mlp: bool = True,
    save_plots: bool = True,
    output_dir: str = "models",
    upload_gdrive: bool = False,
    gdrive_folder: str = "bda_models",
) -> dict:
    """Execute YOLO-based training pipeline.

    Steps
    -----
    1. Load SynTraC dataset and YOLO model.
    2. For each timestep: download images, run YOLO, build feature vector.
    3. Stratified train/test split.
    4. Train XGBoost.
    5. Train PyTorch MLP.
    6. Evaluate both models.
    7. Save models with ``yolo_`` prefix.
    8. Optionally upload to Google Drive.
    """
    pipeline_start = time.time()

    def heartbeat(msg: str):
        elapsed = time.time() - pipeline_start
        print(f"  [{datetime.now():%H:%M:%S}] [{elapsed:>7.1f}s] {msg}")

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # ── 1. Dataset ──────────────────────────────────────────────
    print("\n" + "=" * 56)
    print("  Step 1: Loading YoloDataset")
    print("=" * 56)
    cache_path = None if cache_results == "off" else cache_results
    ds = YoloDataset(
        json_path=json_path,
        img_cache_dir=img_cache_dir,
        yolo_model_path=yolo_model,
        cache_path=cache_path,
        max_samples=10000,

    )
    heartbeat("Dataset loaded, computing summary stats ...")
    stats = ds.summary_stats()
    results["dataset_stats"] = stats

    # ── 2 / 3. Feature vectors & split ──────────────────────────
    print("\n" + "=" * 56)
    print("  Step 2: Building YOLO feature vectors & train/test split")
    print("=" * 56)
    heartbeat("Starting YOLO inference + feature extraction (longest step)")
    X_train, X_test, y_train, y_test, train_ts, test_ts = ds.build_dataset(
        test_size=test_size, return_timesteps=True,
    )
    heartbeat(f"Feature extraction complete — {len(X_train)} train, {len(X_test)} test samples")
    print(f"  Feature dimension:  {X_train.shape[1]}")
    print(f"  Class distribution (train): "
          f"{dict(zip(*np.unique(y_train, return_counts=True)))}")

    # ── 4. XGBoost ──────────────────────────────────────────────
    if train_xgb:
        print("\n" + "=" * 56)
        print("  Step 3: Training XGBoost (YOLO features)")
        print("=" * 56)
        from src.train_model import (
            train_xgboost,
            full_evaluation as evaluate,
            FEATURE_NAMES,
        )

        heartbeat("XGBoost training started")
        t0 = time.time()
        xgb_model, xgb_metrics = train_xgboost(
            X_train, y_train, X_test, y_test,
            save_path=os.path.join(output_dir, "yolo_xgb.json"),
        )
        t_xgb = time.time() - t0
        print(f"  Training time: {t_xgb:.1f}s")
        heartbeat(f"XGBoost trained (acc={xgb_metrics['accuracy']:.4f})")

        print("\n" + "=" * 56)
        print("  Step 4: Evaluating XGBoost (YOLO features)")
        print("=" * 56)
        xgb_eval = evaluate(
            xgb_model, X_test, y_test,
            model_name="YOLO_XGBoost",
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
    if train_mlp:
        print("\n" + "=" * 56)
        print("  Step 5: Training PyTorch MLP (YOLO features)")
        print("=" * 56)
        try:
            from src.train_model import (
                train_mlp_pytorch,
                full_evaluation as evaluate,
                plot_training_history,
                FEATURE_NAMES,
            )

            heartbeat("MLP training started")
            t0 = time.time()
            mlp_model, mlp_metrics, history = train_mlp_pytorch(
                X_train, y_train, X_test, y_test,
                epochs=100,
                patience=15,
                save_path=os.path.join(output_dir, "yolo_mlp.pt"),
            )
            t_mlp = time.time() - t0
            print(f"  Training time: {t_mlp:.1f}s")
            heartbeat(f"MLP trained (acc={mlp_metrics['accuracy']:.4f})")

            if save_plots:
                plot_training_history(
                    history,
                    os.path.join(output_dir, "yolo_mlp_training_curves.png"),
                )

            print("\n" + "=" * 56)
            print("  Step 6: Evaluating PyTorch MLP (YOLO features)")
            print("=" * 56)
            mlp_eval = evaluate(
                mlp_model, X_test, y_test,
                model_name="YOLO_MLP",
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
    print("  Summary — YOLO Model Comparison")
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
        "yolo_xgb.json" if train_xgb else "yolo_mlp.pt",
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

    total_time = time.time() - pipeline_start
    heartbeat("Pipeline complete")

    # ── 9. Google Drive upload ──────────────────────────────────
    if upload_gdrive:
        print("\n" + "=" * 56)
        print("  Step 8: Uploading to Google Drive")
        print("=" * 56)
        heartbeat("Starting upload ...")
        _upload_to_gdrive(
            output_dir, gdrive_folder, cache_results, results, heartbeat
        )
        heartbeat("Upload complete")

    print("\n" + "=" * 56)
    print(f"  YOLO pipeline complete.  Total time: {total_time:.0f}s")
    output_note = f" & Google Drive ({gdrive_folder})" if upload_gdrive else ""
    print(f"  Models saved to: {output_dir}/yolo_*.json / .pt{output_note}")
    print("=" * 56)

    return results


# ═════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Traffic Signal Controller — YOLO-based pipeline"
    )
    parser.add_argument(
        "--json", default="Intersection_camera.json",
        help="Path to SynTraC Intersection_camera.json",
    )
    parser.add_argument(
        "--img-cache", default="yolo_images",
        help="Directory to cache downloaded images",
    )
    parser.add_argument(
        "--yolo-model", default="yolov8n.pt",
        help="YOLO weights file (e.g. yolov8n.pt)",
    )
    parser.add_argument(
        "--cache-results", default="yolo_detection_results.json",
        help="Path to cache YOLO results JSON ('off' to disable)",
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
    parser.add_argument(
        "--upload-gdrive", action="store_true",
        help="Upload outputs to Google Drive after pipeline completes",
    )
    parser.add_argument(
        "--gdrive-folder", default="bda_models",
        help="Google Drive subfolder (or local path if not in Colab)",
    )
    args = parser.parse_args()

    run_pipeline(
        json_path=args.json,
        img_cache_dir=args.img_cache,
        yolo_model=args.yolo_model,
        cache_results=args.cache_results,
        test_size=args.test_size,
        train_xgb=True,
        train_mlp=not args.skip_mlp,
        output_dir=args.output_dir,
        upload_gdrive=args.upload_gdrive,
        gdrive_folder=args.gdrive_folder,
    )
