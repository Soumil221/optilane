"""Dataset class that builds feature vectors from YOLO detections.

Reuses ``features.py::build_feature_vector()`` for feature extraction
and reads ground-truth phase / optimal targets from the SynTraC JSON.

Images are auto-downloaded from HuggingFace and cached locally.
YOLO detections can be cached to a JSON file to avoid re-running
inference on repeated invocations.
"""

import json
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from src.features import (
    build_feature_vector,
    FEATURE_NAMES,
    IMAGE_W,
    IMAGE_H,
)
from src.yolo_detector import YOLODetector

try:
    from tqdm import tqdm as _tqdm
except ImportError:

    class _FallbackTqdm:
        def __init__(self, iterable=None, **kwargs):
            self.iterable = iterable
            self.total = kwargs.pop("total", None) or (
                len(iterable) if hasattr(iterable, "__len__") else None
            )
            self.desc = kwargs.get("desc", "")
            self.n = 0
            self._start = time.time()
            self._last_report = 0.0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def __iter__(self):
            for i, item in enumerate(self.iterable):
                self.n = i + 1
                now = time.time()
                if now - self._last_report > 5.0:
                    pct = ""
                    if self.total:
                        pct = f" ({100 * self.n // self.total}%)"
                    elapsed = now - self._start
                    print(f"  [{self.desc}] {self.n}/{self.total}{pct}  "
                          f"elapsed: {elapsed:.0f}s")
                    self._last_report = now
                yield item
            self.close()

        def update(self, n=1):
            self.n += n

        def close(self):
            if self.total and self.n >= self.total:
                elapsed = time.time() - self._start
                print(f"  [{self.desc}] Done. {self.n} items in {elapsed:.0f}s")

    _tqdm = _FallbackTqdm


HF_IMG_BASE = "https://huggingface.co/datasets/Prithvi180900/SynTraC/resolve/main"

CAMERAS = ["A", "B", "C", "D"]

CAMERA_TO_DIRECTION = {
    "A": "south",
    "B": "north",
    "C": "west",
    "D": "east",
}

DIRECTION_TO_PHASE = {
    "south": 0,
    "north": 1,
    "west": 2,
    "east": 3,
}


class _DownloadProgress:
    """Report download progress via tqdm."""

    def __init__(self, desc: str):
        self.pbar = None
        self.desc = desc

    def __call__(self, block_count: int, block_size: int, total_size: int):
        if self.pbar is None:
            self.pbar = _tqdm(
                total=total_size, unit="B", unit_scale=True, desc=self.desc,
            )
        self.pbar.update(block_size)

    def close(self):
        if self.pbar is not None:
            self.pbar.close()


class YoloDataset:
    """Build feature vectors from YOLO detections on SynTraC images.

    Parameters
    ----------
    json_path : str
        Path to ``Intersection_camera.json``.
    img_cache_dir : str
        Directory to cache downloaded images.
    yolo_model_path : str
        YOLO weights path (e.g. ``yolov8n.pt``).
    cache_path : str or None
        If provided, YOLO detections are saved to / loaded from this
        JSON file to avoid re-running inference.
    device : str or None
        Torch device for YOLO inference.
    """

    def __init__(
        self,
        json_path: str = "Intersection_camera.json",
        img_cache_dir: str = "yolo_images",
        yolo_model_path: str = "yolov8n.pt",
        cache_path: Optional[str] = "yolo_detection_results.json",
        device: Optional[str] = None,
        max_samples: Optional[int] = None,
        sample_seed: int = 42,
    ):
        if not os.path.exists(json_path):
            self._download_json(json_path)
        with open(json_path) as f:
            self.raw = json.load(f)
        self.timesteps = sorted(self.raw.keys(), key=int)
        self._timesteps_green = [
            t for t in self.timesteps if self._has_exactly_one_green(t)
        ]

        if max_samples is not None and max_samples < len(self._timesteps_green):
            rng = np.random.RandomState(sample_seed)
            chosen = rng.choice(
                len(self._timesteps_green), size=max_samples, replace=False
            )
            chosen.sort()
            self._timesteps_green = [self._timesteps_green[i] for i in chosen]
            print(f"  Limiting dataset to {max_samples} timesteps "
                  f"(from {len(self.timesteps)} total, seed={sample_seed})")

        self.img_cache_dir = img_cache_dir
        os.makedirs(img_cache_dir, exist_ok=True)

        self.detector = YOLODetector(yolo_model_path, device=device)
        self.cache_path = cache_path
        self._detection_cache: Dict[str, Dict[str, List[dict]]] = {}

        if cache_path and os.path.exists(cache_path):
            self._load_cache(cache_path)

    # ── JSON helpers ────────────────────────────────────────────

    @staticmethod
    def _download_json(path: str) -> None:
        url = (
            "https://huggingface.co/datasets/Prithvi180900/SynTraC/"
            "resolve/main/Intersection_camera.json"
        )
        print(f"Downloading SynTraC JSON (~127 MB) from HuggingFace ...")
        prog = _DownloadProgress("  JSON")
        urllib.request.urlretrieve(url, path, reporthook=prog)
        prog.close()
        print(f"  Saved to {path}")

    @staticmethod
    def _image_path_to_url(local_path: str) -> str:
        parts = local_path.strip().split("/")
        return f"{HF_IMG_BASE}/{parts[-2]}/{parts[-1]}"

    # ── per-timestep queries ────────────────────────────────────

    def _has_exactly_one_green(self, timestep: str) -> bool:
        entry = self.raw[timestep]
        green_count = sum(
            1 for c in CAMERAS if entry[c]["traffic_light"] == "Green"
        )
        return green_count == 1

    def get_phase(self, timestep: str) -> int:
        """Return current phase (0-3) or -1 for transition frames."""
        entry = self.raw[timestep]
        for i, cam in enumerate(CAMERAS):
            if entry[cam]["traffic_light"] == "Green":
                return i
        return -1

    def compute_optimal_phase(self, timestep: str) -> int:
        """Optimal phase = green for the most congested direction
        (based on ground-truth vehicle counts)."""
        entry = self.raw[timestep]
        counts = []
        for cam in CAMERAS:
            c = 0
            for lane in ("Lane1", "Lane2"):
                c += entry[cam][lane]["total_vehicles"]
            counts.append(c)
        best_direction = list(CAMERA_TO_DIRECTION.values())[int(np.argmax(counts))]
        return DIRECTION_TO_PHASE[best_direction]

    def get_queue_lengths(self, timestep: str) -> np.ndarray:
        """Return (4,) array of queue lengths [A, B, C, D]."""
        entry = self.raw[timestep]
        return np.array(
            [entry[c]["Individual_camera_reward"]["queue_length"] for c in CAMERAS],
            dtype=np.int32,
        )

    # ── image download ──────────────────────────────────────────

    def _ensure_image(self, timestep: str, cam: str) -> str:
        """Download a single camera image if not already cached.
        Returns the local path."""
        dest = Path(self.img_cache_dir) / f"ts{timestep}_{cam}.jpg"
        if dest.exists() and dest.stat().st_size > 0:
            return str(dest)

        entry = self.raw[timestep]
        url = self._image_path_to_url(entry[cam]["image"])

        try:
            urllib.request.urlretrieve(url, str(dest))
        except Exception as e:
            print(f"  [WARN] Failed to download ts={timestep} cam={cam}: {e}")
        return str(dest)

    def _ensure_images(self, timestep: str) -> Dict[str, str]:
        """Ensure all 4 camera images are cached. Returns ``{cam: path}``."""
        return {cam: self._ensure_image(timestep, cam) for cam in CAMERAS}

    # ── YOLO inference ──────────────────────────────────────────

    def _detect_timestep(self, timestep: str) -> Dict[str, List[dict]]:
        """Run YOLO on all 4 camera images for a timestep.
        Returns cached result if available."""
        if timestep in self._detection_cache:
            return self._detection_cache[timestep]

        image_paths = self._ensure_images(timestep)
        detections = self.detector.detect(image_paths)
        self._detection_cache[timestep] = detections
        return detections

    # ── cache persistence ───────────────────────────────────────

    def _load_cache(self, path: str) -> None:
        """Load pre-computed YOLO detections from a JSON file
        (e.g. exported by the YOLO notebook)."""
        try:
            with open(path) as f:
                data = json.load(f)
            for sample in data.get("samples", []):
                ts = str(sample["timestep"])
                self._detection_cache[ts] = {}
                for cam in CAMERAS:
                    cam_data = sample["cameras"].get(cam, {})
                    raw_dets = cam_data.get("yolo_detections", [])
                    converted = []
                    for d in raw_dets:
                        converted.append({
                            "x1": d["x1"],
                            "y1": d["y1"],
                            "x2": d["x2"],
                            "y2": d["y2"],
                            "confidence": d.get("confidence", 1.0),
                            "class": d.get("class", 0),
                            "name": d.get("name", "car"),
                        })
                    self._detection_cache[ts][cam] = converted
            print(f"  Loaded {len(data.get('samples', []))} cached YOLO results "
                  f"from {path}")
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  [WARN] Failed to load cache from {path}: {e}")

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        export = {
            "metadata": {
                "source": "YoloDataset — auto-generated",
                "n_timesteps": len(self._detection_cache),
                "yolo_model": str(getattr(self.detector.model, "ckpt_path", "yolov8n.pt")),
            },
            "samples": [],
        }
        for ts in sorted(self._detection_cache.keys(), key=int):
            sample = {"timestep": int(ts), "cameras": {}}
            for cam in CAMERAS:
                sample["cameras"][cam] = {
                    "yolo_detections": self._detection_cache[ts].get(cam, []),
                }
            export["samples"].append(sample)

        with open(self.cache_path, "w") as f:
            json.dump(export, f, indent=2)
        print(f"  Cached {len(export['samples'])} YOLO results to {self.cache_path}")

    # ── feature extraction ──────────────────────────────────────

    def compute_feature_vector(self, timestep: str) -> np.ndarray:
        """Build 8-d feature vector from YOLO detections.

        Feature order::

            [n_veh, s_veh, e_veh, w_veh, total_veh,
             avg_box_area, occupied_ratio, current_phase]
        """
        detections = self._detect_timestep(timestep)
        phase = self.get_phase(timestep)
        return build_feature_vector(detections, phase, (IMAGE_W, IMAGE_H))

    # ── dataset building ────────────────────────────────────────

    def build_dataset(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        return_timesteps: bool = False,
    ) -> Tuple:
        """Build train/test splits from YOLO-derived feature vectors.

        Parameters
        ----------
        test_size : float
            Fraction of data for testing.
        random_state : int
            Random seed for reproducible split.
        return_timesteps : bool
            If True, also return the timestep keys for each split
            (needed by ``simulate_queue_reduction``).

        Returns
        -------
        (X_train, X_test, y_train, y_test) or
        (X_train, X_test, y_train, y_test, train_ts, test_ts)
        """
        num_cached = sum(
            1 for ts in self._timesteps_green if ts in self._detection_cache
        )
        total = len(self._timesteps_green)
        if num_cached < total:
            print(f"  YOLO inference needed for {total - num_cached}/{total} timesteps "
                  f"(cached: {num_cached})")
        else:
            print(f"  All {total} timesteps already cached — skipping YOLO inference")

        X, y = [], []
        for ts in _tqdm(self._timesteps_green, desc="YOLO inference"):
            X.append(self.compute_feature_vector(ts))
            y.append(self.compute_optimal_phase(ts))

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)

        all_idx = np.arange(len(X))
        train_idx, test_idx = train_test_split(
            all_idx,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        self._save_cache()

        if return_timesteps:
            train_ts = [self._timesteps_green[i] for i in train_idx]
            test_ts = [self._timesteps_green[i] for i in test_idx]
            return X_train, X_test, y_train, y_test, train_ts, test_ts

        return X_train, X_test, y_train, y_test

    # ── summary ─────────────────────────────────────────────────

    def summary_stats(self) -> dict:
        """Print and return dataset statistics."""
        total = len(self.timesteps)
        clean = len(self._timesteps_green)

        phase_dist: Dict[int, int] = Counter()
        veh_counts = []
        q_lens = []
        yolo_counts = []

        for ts in _tqdm(self._timesteps_green, desc="Summary stats"):
            phase_dist[self.get_phase(ts)] += 1
            entry = self.raw[ts]
            vc = sum(
                entry[c]["Lane1"]["total_vehicles"] + entry[c]["Lane2"]["total_vehicles"]
                for c in CAMERAS
            )
            veh_counts.append(vc)
            q_lens.append(float(np.sum(self.get_queue_lengths(ts))))

            dets = self._detect_timestep(ts)
            yc = sum(len(dets.get(c, [])) for c in CAMERAS)
            yolo_counts.append(yc)

        stats = {
            "total_timesteps": total,
            "green_phase_frames": clean,
            "transition_frames": total - clean,
            "phase_distribution": dict(sorted(phase_dist.items())),
            "avg_vehicles_per_frame_gt": float(np.mean(veh_counts)),
            "avg_vehicles_per_frame_yolo": float(np.mean(yolo_counts)),
            "avg_queue_length": float(np.mean(q_lens)),
            "max_vehicles_gt": int(np.max(veh_counts)),
        }

        print("=" * 52)
        print("  YoloDataset Summary")
        print("=" * 52)
        print(f"  Total timesteps:                {total}")
        print(f"  Clear-phase frames:             {clean}")
        print(f"  Transition frames:              {total - clean}")
        print(f"  Phase distribution:             {dict(sorted(phase_dist.items()))}")
        print(f"  Avg vehicles / frame (GT):      {stats['avg_vehicles_per_frame_gt']:.1f}")
        print(f"  Avg vehicles / frame (YOLO):    {stats['avg_vehicles_per_frame_yolo']:.1f}")
        print(f"  Avg total queue length:         {stats['avg_queue_length']:.1f}")
        print(f"  Max vehicles in frame (GT):     {stats['max_vehicles_gt']}")
        print("=" * 52)

        return stats
