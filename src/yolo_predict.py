"""One-shot YOLO → traffic signal phase prediction CLI.

Runs YOLOv8 on 4 intersection camera images, builds a feature vector,
and predicts the optimal signal phase from a trained model.

Usage
-----
    # provide 4 image paths explicitly
    python -m src.yolo_predict \\
        --image-a /path/to/ts100_A.jpg \\
        --image-b /path/to/ts100_B.jpg \\
        --image-c /path/to/ts100_C.jpg \\
        --image-d /path/to/ts100_D.jpg

    # use a timestep + image directory
    python -m src.yolo_predict --ts 100 --img-dir sample_images

    # specify a different trained model
    python -m src.yolo_predict --ts 100 --model models/yolo_xgb.json
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.features import build_feature_vector, FEATURE_NAMES, IMAGE_W, IMAGE_H
from src.yolo_detector import YOLODetector


def predict_from_images(
    model_path: str,
    image_paths: dict,
    yolo_model: str = "yolov8n.pt",
    current_phase: int = -1,
    verbose: bool = True,
) -> dict:
    """Run full YOLO → features → prediction pipeline on 4 camera images.

    Parameters
    ----------
    model_path : str
        Path to trained model (.json for XGBoost, .pt for MLP).
    image_paths : dict
        ``{"A": path, "B": path, "C": path, "D": path}``.
    yolo_model : str
        YOLO weights file.
    current_phase : int
        Current signal phase (0-3) or -1 if unknown.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict with keys ``predicted_phase``, ``confidence``, ``feature_vector``,
    ``per_camera_counts``.
    """
    if verbose:
        print(f"  YOLO model:  {yolo_model}")
        print(f"  Trained model: {model_path}")

    detector = YOLODetector(yolo_model)
    detections = detector.detect(image_paths)

    per_camera_counts = {
        cam: len(dets) for cam, dets in detections.items()
    }
    if verbose:
        print(f"  Detections per camera: {per_camera_counts}")

    fv = build_feature_vector(detections, current_phase, (IMAGE_W, IMAGE_H))
    if verbose:
        print(f"  Feature vector: {dict(zip(FEATURE_NAMES, fv.tolist()))}")

    from src.predict import TrafficSignalPredictor

    predictor = TrafficSignalPredictor(model_path)
    result = predictor.predict_from_detections(detections, current_phase)
    result["per_camera_counts"] = per_camera_counts
    result["feature_vector"] = fv.tolist()

    if verbose:
        phase = result["predicted_phase"]
        conf = result.get("confidence", {})
        print(f"  Predicted phase: {phase}")
        print(f"  Confidence:      {conf.get(f'phase_{phase}', 'N/A'):.4f}")

    return result


def _resolve_image_paths(args) -> dict:
    """Resolve image paths from CLI args."""
    if args.image_a and args.image_b and args.image_c and args.image_d:
        return {
            "A": args.image_a,
            "B": args.image_b,
            "C": args.image_c,
            "D": args.image_d,
        }
    if args.ts is not None and args.img_dir:
        img_dir = Path(args.img_dir)
        return {
            cam: str(img_dir / f"ts{args.ts}_{cam}.jpg")
            for cam in ["A", "B", "C", "D"]
        }
    return {}


# ═════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO → Traffic Signal Phase Prediction"
    )
    img_group = parser.add_argument_group("Image sources (pick one)")
    img_group.add_argument("--image-a", help="Camera A image path")
    img_group.add_argument("--image-b", help="Camera B image path")
    img_group.add_argument("--image-c", help="Camera C image path")
    img_group.add_argument("--image-d", help="Camera D image path")
    img_group.add_argument("--ts", type=int, help="Timestep number")
    img_group.add_argument("--img-dir", default="yolo_images",
                           help="Image directory (used with --ts)")

    parser.add_argument("--model", default="models/yolo_xgb.json",
                        help="Trained model path (.json / .pt)")
    parser.add_argument("--yolo-model", default="yolov8n.pt",
                        help="YOLO weights")
    parser.add_argument("--phase", type=int, default=-1,
                        help="Current signal phase (0-3, default -1=unknown)")
    parser.add_argument("--json", help="Optional: print as JSON", action="store_true")

    args = parser.parse_args()

    image_paths = _resolve_image_paths(args)
    missing = [cam for cam, p in image_paths.items() if not os.path.exists(p)]
    if missing:
        parser.error(f"Missing images: {missing}. Provide --image-{a,b,c,d} "
                     f"or --ts with --img-dir")
    if not image_paths:
        parser.error("No images provided. Use --image-a/b/c/d or --ts + --img-dir")
    if len(image_paths) != 4:
        parser.error("All 4 camera images (A, B, C, D) are required")

    result = predict_from_images(
        args.model, image_paths,
        yolo_model=args.yolo_model,
        current_phase=args.phase,
        verbose=not args.json,
    )

    if args.json:
        print(json.dumps(result, indent=2, default=str))
