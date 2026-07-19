import json
import os
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

HF_JSON_URL = (
    "https://huggingface.co/datasets/Prithvi180900/SynTraC/"
    "resolve/main/Intersection_camera.json"
)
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

IMAGE_W, IMAGE_H = 1920, 1080


class SynTraCDataset:
    """Loads SynTraC `Intersection_camera.json` and provides feature vectors
    and optimal-phase targets for training a supervised signal controller.

    Camera → direction mapping:
        A → southbound
        B → northbound
        C → westbound
        D → eastbound

    Signal phases (one direction gets *Green* at a time):
        0 → A is Green  (southbound)
        1 → B is Green  (northbound)
        2 → C is Green  (westbound)
        3 → D is Green  (eastbound)
    """

    def __init__(self, json_path: Optional[str] = None):
        if json_path is None:
            json_path = self._resolve_json_path()
        with open(json_path) as f:
            self.raw = json.load(f)
        self.timesteps = sorted(self.raw.keys(), key=int)
        self._timesteps_green = [
            t for t in self.timesteps if self._has_exactly_one_green(t)
        ]

    # ── helpers ────────────────────────────────────────────────

    @staticmethod
    def _resolve_json_path() -> str:
        candidates = [
            "Intersection_camera.json",
            "data/raw/Intersection_camera.json",
            "data/Intersection_camera.json",
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        print("Intersection_camera.json not found locally – downloading "
              f"(~127 MB) from HuggingFace …")
        return SynTraCDataset._download_json()

    @staticmethod
    def _download_json(path: str = "Intersection_camera.json") -> str:
        urllib.request.urlretrieve(HF_JSON_URL, path)
        print(f"Downloaded to {path}")
        return path

    @staticmethod
    def image_path_to_url(local_path: str) -> str:
        """Convert a CARLA absolute image path to an HF download URL."""
        parts = local_path.strip().split("/")
        return f"{HF_IMG_BASE}/{parts[-2]}/{parts[-1]}"

    @staticmethod
    def get_image_url(entry: dict, camera: str) -> str:
        return SynTraCDataset.image_path_to_url(entry[camera]["image"])

    # ── per-timestep queries ───────────────────────────────────

    def _has_exactly_one_green(self, timestep: str) -> bool:
        entry = self.raw[timestep]
        return sum(1 for c in CAMERAS if entry[c]["traffic_light"] == "Green") == 1

    def get_vehicle_counts(self, timestep: str) -> Dict[str, int]:
        """Return ``{direction: total_vehicles}`` across both lanes."""
        entry = self.raw[timestep]
        counts = {}
        for cam, direction in CAMERA_TO_DIRECTION.items():
            c = entry[cam]
            counts[direction] = (
                c["Lane1"]["total_vehicles"] + c["Lane2"]["total_vehicles"]
            )
        return counts

    def get_all_bboxes(self, timestep: str) -> np.ndarray:
        """Return *(N, 5)* array ``[x1, y1, x2, y2, area]`` or empty."""
        entry = self.raw[timestep]
        boxes = []
        for cam in CAMERAS:
            for lane in ("Lane1", "Lane2"):
                for v in entry[cam][lane]["vehicles"]:
                    x1, y1, x2, y2 = v["coordinates"]
                    boxes.append([x1, y1, x2, y2, (x2 - x1) * (y2 - y1)])
        return np.array(boxes, dtype=np.float32).reshape(-1, 5)

    def get_phase(self, timestep: str) -> int:
        """Return current phase (0-3) or **-1** for transition frames."""
        entry = self.raw[timestep]
        for i, cam in enumerate(CAMERAS):
            if entry[cam]["traffic_light"] == "Green":
                return i
        return -1

    def get_queue_lengths(self, timestep: str) -> np.ndarray:
        """Return *(4,)* array ``[q_A, q_B, q_C, q_D]``."""
        entry = self.raw[timestep]
        return np.array(
            [entry[c]["Individual_camera_reward"]["queue_length"] for c in CAMERAS],
            dtype=np.int32,
        )

    # ── feature extraction ─────────────────────────────────────

    def compute_feature_vector(self, timestep: str) -> np.ndarray:
        """8-d feature vector:

        ``[n_veh, s_veh, e_veh, w_veh, total_veh,
           avg_box_area, occupied_ratio, phase_idx]``

        *phase_idx* is the current signal phase (0-3) or -1 for
        transition frames.
        """
        counts = self.get_vehicle_counts(timestep)
        bboxes = self.get_all_bboxes(timestep)
        phase = self.get_phase(timestep)

        n = counts["north"]
        s = counts["south"]
        e = counts["east"]
        w = counts["west"]
        total = n + s + e + w

        if len(bboxes):
            avg_area = float(np.mean(bboxes[:, 4]))
            occ_ratio = float(np.sum(bboxes[:, 4])) / (4 * IMAGE_W * IMAGE_H)
        else:
            avg_area = 0.0
            occ_ratio = 0.0

        return np.array([n, s, e, w, total, avg_area, occ_ratio, phase],
                        dtype=np.float32)

    def compute_optimal_phase(self, timestep: str) -> int:
        """Optimal phase = give green to the **most congested** direction
        (highest vehicle count).  Maximises throughput by serving the
        busiest approach.
        """
        counts = self.get_vehicle_counts(timestep)
        direction_counts = [
            counts["north"],
            counts["south"],
            counts["east"],
            counts["west"],
        ]
        best_direction = list(CAMERA_TO_DIRECTION.values())[np.argmax(direction_counts)]
        return DIRECTION_TO_PHASE[best_direction]

    # ── train / test split ─────────────────────────────────────

    def build_dataset(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        return_timesteps: bool = False,
    ) -> Tuple:
        """Build train / test splits.

        Parameters
        ----------
        test_size : float
            Fraction of data to hold out for testing.
        random_state : int
            Random seed for reproducible splits.
        return_timesteps : bool
            If True, also return the timestep keys for train and test
            (needed by ``simulate_queue_reduction``).

        Returns
        -------
        (X_train, X_test, y_train, y_test) or
        (X_train, X_test, y_train, y_test, train_ts, test_ts)
        """
        X, y = [], []
        for ts in self._timesteps_green:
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

        if return_timesteps:
            train_ts = [self._timesteps_green[i] for i in train_idx]
            test_ts = [self._timesteps_green[i] for i in test_idx]
            return X_train, X_test, y_train, y_test, train_ts, test_ts

        return X_train, X_test, y_train, y_test

    # ── summary ────────────────────────────────────────────────

    def summary_stats(self) -> dict:
        total = len(self.timesteps)
        clean = len(self._timesteps_green)

        phase_dist: Dict[int, int] = Counter()
        for ts in self._timesteps_green:
            phase_dist[self.get_phase(ts)] += 1

        veh_counts, q_lens = [], []
        for ts in self._timesteps_green:
            veh_counts.append(sum(self.get_vehicle_counts(ts).values()))
            q_lens.append(float(np.sum(self.get_queue_lengths(ts))))

        stats = {
            "total_timesteps": total,
            "green_phase_frames": clean,
            "transition_frames": total - clean,
            "phase_distribution": dict(sorted(phase_dist.items())),
            "avg_vehicles_per_frame": float(np.mean(veh_counts)),
            "avg_queue_length": float(np.mean(q_lens)),
            "max_vehicles": int(np.max(veh_counts)),
        }

        print("=" * 52)
        print("  SynTraC Dataset Summary")
        print("=" * 52)
        print(f"  Total timesteps:          {total}")
        print(f"  Clear-phase frames:       {clean}")
        print(f"  Transition frames:        {total - clean}")
        print(f"  Phase distribution:       {dict(sorted(phase_dist.items()))}")
        print(f"  Avg vehicles / frame:     {stats['avg_vehicles_per_frame']:.1f}")
        print(f"  Avg total queue length:   {stats['avg_queue_length']:.1f}")
        print(f"  Max vehicles in frame:    {stats['max_vehicles']}")
        print("=" * 52)

        return stats
