"""
pill_postprocess.py
────────────────────────────────────────────────────────────────────────────
Post-processing utilities for Ultralytics YOLO pill-detection results.

Functions
─────────
• add_color_tags(image, results)      → draws colour tags under boxes
• count_by_class_and_color(results)   → returns dict like
                                        {'round (yellow)': 2, …}

Colour detection
────────────────
* Works in HSV space with simple inRange masks.
* Capsules are automatically split in half; if both halves share the
  same colour it's treated as a 1-colour capsule, otherwise as 'c1/c2'.
* Thresholds & MIN_SHARE are easy to tweak for your lighting.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics.engine.results import Results

COLOUR_THRESHOLDS: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
    # ↓ lower-HSV                          ↑ upper-HSV
    "red": [
        (np.array([0, 120, 60]), np.array([10, 255, 255])),
        (np.array([160, 120, 60]), np.array([179, 255, 255])),
    ],
    "pink": [
        (np.array([160, 40, 60]), np.array([179, 120, 255])),
        (np.array([0, 40, 60]), np.array([10, 120, 255])),
    ],
    "yellow": [
        (np.array([15, 80, 60]), np.array([35, 255, 255])),
    ],
    "green": [
        (np.array([36, 100, 60]), np.array([85, 255, 255])),
    ],
    "blue": [
        (np.array([90, 100, 60]), np.array([130, 255, 255])),
    ],
    "white": [  # low saturation, high value
        (np.array([0, 0, 200]), np.array([179, 40, 255])),
    ],
}

UNKNOWN = "unknown"
MIN_SHARE = 0.05  # 5 % of ROI pixels needed to accept a colour


def _classify_colour(hsv_roi: np.ndarray) -> str:
    """
    Majority-vote colour classification for a single ROI.
    Returns 'unknown' if no colour passes MIN_SHARE.
    """
    h, w = hsv_roi.shape[:2]
    if max(h, w) > 120:  # speed-up
        scale = 120 / max(h, w)
        hsv_roi = cv2.resize(hsv_roi, (int(w * scale), int(h * scale)))

    total_px = hsv_roi.shape[0] * hsv_roi.shape[1]
    votes = {c: 0 for c in COLOUR_THRESHOLDS}

    for col, ranges in COLOUR_THRESHOLDS.items():
        mask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv_roi, lo, hi)
        votes[col] = int(mask.sum() / 255)

    winner, cnt = max(votes.items(), key=lambda kv: kv[1])
    return winner if cnt / total_px >= MIN_SHARE else UNKNOWN


def _split_capsule(roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split a capsule ROI in half along its long axis.
    Returns (half1, half2).
    """
    h, w = roi.shape[:2]
    if w >= h:  # horizontal capsule
        mid = w // 2
        return roi[:, :mid], roi[:, mid:]
    else:  # vertical capsule
        mid = h // 2
        return roi[:mid, :], roi[mid:, :]


def _draw_label(img: np.ndarray, text: str, x: int, y: int) -> None:
    """Fast, opaque label strip."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.4, 2)
    x1, y1 = max(x, 0), max(y - th - 6, 0)
    x2, y2 = min(x + tw + 4, img.shape[1] - 1), min(y, img.shape[0] - 1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.putText(img, text, (x1 + 2, y - 4), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def _colour_label_for_detection(roi: np.ndarray, is_capsule: bool) -> str:
    """
    Returns a string like 'yellow', 'white/pink', etc.
    """
    if not is_capsule:
        return _classify_colour(roi)

    h1, h2 = _split_capsule(roi)
    c1, c2 = _classify_colour(h1), _classify_colour(h2)

    if c1 == UNKNOWN and c2 == UNKNOWN:
        return UNKNOWN
    if c1 == c2 or c2 == UNKNOWN:
        return c1
    if c1 == UNKNOWN:
        return c2
    return "/".join(sorted((c1, c2)))


def add_color_tags(
    image_bgr: np.ndarray, results: Results, capsule_class_name: str = "capsule"
) -> List[str]:
    """Draw labels and return the stats (per class/color count)"""
    names = results.names
    colour_labels = []
    hsv_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    for xyxy, cls_id in zip(
        results.boxes.xyxy.cpu().numpy(), results.boxes.cls.int().cpu().numpy()
    ):
        x1, y1, x2, y2 = map(int, xyxy)
        roi_hsv = hsv_full[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)]
        if roi_hsv.size == 0:
            colour_labels.append(UNKNOWN)
            continue

        is_capsule = names[cls_id] == capsule_class_name
        colour_lbl = _colour_label_for_detection(roi_hsv, is_capsule)
        colour_labels.append(colour_lbl)
        _draw_label(image_bgr, colour_lbl, x1, y2 + 16)

    stats = Counter(
        f"{results.names[cid]} ({lbl})"
        for cid, lbl in zip(results.boxes.cls.int().cpu().numpy(), colour_labels)
        if lbl != UNKNOWN
    )

    # sort it by keys (alphabetically)
    stats = dict(sorted(stats.items()))

    return stats
