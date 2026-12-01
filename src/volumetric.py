"""2D-to-3D tumor volume, Equation (13)."""

from __future__ import annotations

import numpy as np


def volume_mm3(masks: np.ndarray, dx: float, dy: float, dz: float, gap: float) -> float:
    """Aggregate slice masks into a physical volume.

    Vol_3D = (sum_k sum_i sum_j m_ij^(k) * Δx * Δy) * (Δz + δ)

    `masks` is a stack of shape (K, H, W) or a single (H, W) mask.
    Spacing arguments are millimetres. Positive voxels are mask values > 0.
    """
    stack = np.asarray(masks)
    if stack.ndim == 2:
        stack = stack[None, ...]
    if stack.ndim != 3:
        raise ValueError("masks must have shape (H, W) or (K, H, W)")
    if min(dx, dy, dz) <= 0:
        raise ValueError("pixel spacing and slice thickness must be positive")
    if gap < 0:
        raise ValueError("inter-slice gap must be non-negative")
    pixel_count = float(np.sum(stack > 0))
    return pixel_count * float(dx) * float(dy) * (float(dz) + float(gap))


def volume_cm3(masks: np.ndarray, dx: float, dy: float, dz: float, gap: float) -> float:
    """Equation (13) converted from mm³ to cm³."""
    return volume_mm3(masks, dx, dy, dz, gap) / 1000.0


def spacing_from_dicom(path: str) -> tuple[float, float, float, float]:
    """Read Δx, Δy, Δz, and δ from DICOM pixel spacing and slice geometry.

    δ is SpacingBetweenSlices - SliceThickness when both tags exist, else 0.
    """
    import pydicom

    dataset = pydicom.dcmread(path, stop_before_pixels=True)
    dy, dx = (float(value) for value in dataset.PixelSpacing)
    dz = float(dataset.SliceThickness)
    between = getattr(dataset, "SpacingBetweenSlices", None)
    gap = 0.0 if between is None else max(float(between) - dz, 0.0)
    return dx, dy, dz, gap
