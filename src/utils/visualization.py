"""Overlay utilities for YOLO-Attention boxes and ensemble masks."""

from __future__ import annotations

import cv2
import numpy as np

COLORS = {
    "glioma": (255, 0, 0),
    "meningioma": (0, 255, 0),
    "pituitary": (0, 128, 255),
    "default": (200, 200, 200),
}


def apply_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.4) -> np.ndarray:
    overlay = image.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)


def draw_detections(image: np.ndarray, records: list[dict], mask: np.ndarray | None = None) -> np.ndarray:
    """Draw atlas-grounded detections. `records` use bbox_xyxy, score, and class."""
    output = image.copy()
    if output.dtype != np.uint8:
        output = np.clip(output, 0, 255).astype(np.uint8)
    if mask is not None and np.any(mask):
        output = apply_mask(output, mask, COLORS["default"])
    for record in records:
        color = COLORS.get(record["class"], COLORS["default"])
        x1, y1, x2, y2 = (int(value) for value in record["bbox_xyxy"])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        region = record.get("atlas_region") or "unassigned"
        label = f"{record['class']} {record['score']:.2f} | {region}"
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return output
