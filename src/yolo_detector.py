"""YOLO inference wrapper for SynTraC vehicle detection.

Usage
-----
    detector = YOLODetector("yolov8n.pt")
    detections = detector.detect({"A": img_a, "B": img_b, ...})
    # detections["A"] = [{"x1":.., "y1":.., "x2":.., "y2":.., "confidence":.., "class":.., "name":..}, ...]
"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}

IMAGE_W, IMAGE_H = 1920, 1080


class YOLODetector:
    def __init__(self, model_path: str = "yolov8n.pt", device: Optional[str] = None):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.device = device or ("cuda" if self._cuda_available() else "cpu")
        self.model.to(self.device)

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def detect(
        self,
        images: Dict[str, Union[str, np.ndarray]],
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        filter_vehicles: bool = True,
    ) -> Dict[str, List[dict]]:
        """Run YOLO inference on per-camera images.

        Parameters
        ----------
        images : dict
            ``{"A": path_or_array, "B": path_or_array, ...}``
        conf_threshold : float
            Confidence threshold passed to YOLO.
        iou_threshold : float
            NMS IoU threshold.
        filter_vehicles : bool
            If True, keep only COCO vehicle classes (car, truck, bus,
            motorcycle, bicycle).

        Returns
        -------
        dict
            ``{"A": [detection_dict, ...], "B": [...], ...}``
            Each detection dict::

                {"x1": int, "y1": int, "x2": int, "y2": int,
                 "confidence": float, "class": int, "name": str}
        """
        results = {}
        for cam, img_src in images.items():
            if isinstance(img_src, str) and not Path(img_src).exists():
                results[cam] = []
                continue

            raw = self.model(
                img_src,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False,
                device=self.device,
            )[0]

            dets = []
            if raw.boxes is not None:
                for box, cls_id, conf in zip(
                    raw.boxes.xyxy.cpu().numpy(),
                    raw.boxes.cls.cpu().numpy(),
                    raw.boxes.conf.cpu().numpy(),
                ):
                    x1, y1, x2, y2 = map(int, box)
                    name = self.model.names[int(cls_id)]
                    if filter_vehicles and name not in VEHICLE_CLASSES:
                        continue
                    dets.append({
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "confidence": float(conf),
                        "class": int(cls_id),
                        "name": name,
                    })
            results[cam] = dets
        return results

    def detect_from_paths(
        self,
        image_dir: str,
        timestep: str,
        cameras: Optional[List[str]] = None,
    ) -> Dict[str, List[dict]]:
        """Convenience: load images from ``{image_dir}/ts{timestep}_{cam}.jpg``
        and run detection."""
        if cameras is None:
            cameras = ["A", "B", "C", "D"]
        images = {}
        for cam in cameras:
            path = Path(image_dir) / f"ts{timestep}_{cam}.jpg"
            if path.exists():
                img = cv2.imread(str(path))
                if img is not None:
                    images[cam] = img
        return self.detect(images)
