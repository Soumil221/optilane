import json
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── constants (shared semantic meaning with dataset.py) ──────────

CAMERAS = ["A", "B", "C", "D"]

CAMERA_TO_DIRECTION: Dict[str, str] = {
    "A": "south",
    "B": "north",
    "C": "west",
    "D": "east",
}

DIRECTION_ORDER = ["north", "south", "east", "west"]

PHASE_TO_CAMERA = {0: "A", 1: "B", 2: "C", 3: "D"}

IMAGE_W, IMAGE_H = 1920, 1080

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


# ── helpers ──────────────────────────────────────────────────────


def get_directional_counts(
    camera_detections: Dict[str, List[dict]],
) -> Dict[str, int]:
    """Return ``{direction: count}`` from per-camera detection lists."""
    return {
        CAMERA_TO_DIRECTION[cam]: len(camera_detections.get(cam, []))
        for cam in CAMERAS
    }


def flatten_bboxes(
    camera_detections: Dict[str, List[dict]],
) -> List[dict]:
    """Merge all camera bboxes into a single flat list."""
    boxes = []
    for cam in CAMERAS:
        boxes.extend(camera_detections.get(cam, []))
    return boxes


def compute_aggregate_stats(
    bboxes: List[dict],
    image_size: Tuple[int, int] = (IMAGE_W, IMAGE_H),
) -> Tuple[float, float]:
    """Return ``(avg_box_area, occupied_ratio)``.

    ``occupied_ratio = total box area / (4 × image area)``
    (4 cameras each contributing one image).
    """
    if not bboxes:
        return 0.0, 0.0

    areas = []
    for b in bboxes:
        w = b["x2"] - b["x1"]
        h = b["y2"] - b["y1"]
        areas.append(w * h)

    avg_area = float(np.mean(areas))
    total_area = float(np.sum(areas))
    occ_ratio = total_area / (4 * image_size[0] * image_size[1])

    return avg_area, occ_ratio


def build_feature_vector(
    camera_detections: Dict[str, List[dict]],
    current_phase: int,
    image_size: Tuple[int, int] = (IMAGE_W, IMAGE_H),
) -> np.ndarray:
    """Construct an 8-d feature vector from per-camera detections.

    Parameters
    ----------
    camera_detections:
        ``{"A": [{"x1":..,"y1":..,"x2":..,"y2":..}, ...], "B": [...], ...}``
    current_phase:
        Current traffic light phase (0-3), or -1 for transition frames.
    image_size:
        ``(width, height)`` of a single camera image.

    Returns
    -------
    ndarray of shape ``(8,)``:
        ``[n_veh, s_veh, e_veh, w_veh, total_veh,
           avg_box_area, occupied_ratio, current_phase]``
    """
    dir_counts = get_directional_counts(camera_detections)
    n = dir_counts["north"]
    s = dir_counts["south"]
    e = dir_counts["east"]
    w = dir_counts["west"]
    total = n + s + e + w

    all_boxes = flatten_bboxes(camera_detections)
    avg_area, occ_ratio = compute_aggregate_stats(all_boxes, image_size)

    return np.array(
        [n, s, e, w, total, avg_area, occ_ratio, current_phase],
        dtype=np.float32,
    )


# ── convenience for SynTraC JSON format ─────────────────────────


def extract_detections_from_json_entry(
    entry: dict,
) -> Dict[str, List[dict]]:
    """Convert a SynTraC JSON timestep entry into the standard
    ``camera_detections`` dict consumed by ``build_feature_vector``.

    Each vehicle becomes ``{"x1":.., "y1":.., "x2":.., "y2":..}``.
    """
    out: Dict[str, List[dict]] = {}
    for cam in CAMERAS:
        boxes = []
        for lane in ("Lane1", "Lane2"):
            for v in entry[cam][lane]["vehicles"]:
                x1, y1, x2, y2 = v["coordinates"]
                boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        out[cam] = boxes
    return out


def get_phase_from_entry(entry: dict) -> int:
    """Return the active Green phase (0-3) or -1 if transition."""
    for i, cam in enumerate(CAMERAS):
        if entry[cam]["traffic_light"] == "Green":
            return i
    return -1


def json_entry_to_feature_vector(entry: dict) -> np.ndarray:
    """One-shot: extract detections + phase from JSON entry and
    return the 8-d feature vector."""
    dets = extract_detections_from_json_entry(entry)
    phase = get_phase_from_entry(entry)
    return build_feature_vector(dets, phase)
