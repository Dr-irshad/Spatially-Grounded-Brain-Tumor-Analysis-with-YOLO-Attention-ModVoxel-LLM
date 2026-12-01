"""Preprocessing from Sections 3.5 and 3.7.3."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import INPUT_SIZE, ISOTROPIC_MM


def zscore(image: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standardize intensities to μ = 0 and σ = 1.

    The manuscript does not publish a cohort-level mean or standard deviation.
    Each array is therefore standardized on its own values, which enforces the
    published (μ, σ) pair.
    """
    array = np.asarray(image, dtype=np.float32)
    return (array - float(array.mean())) / (float(array.std()) + eps)


def resample_isotropic(image: np.ndarray, spacing_yx: tuple[float, float], order: int = 3) -> np.ndarray:
    """Resample a slice to 1 mm³ in-plane spacing with B-spline interpolation.

    `spacing_yx` is (Δy, Δx) in millimetres. `order=3` is cubic B-spline.
    """
    spacing_y, spacing_x = spacing_yx
    if spacing_y <= 0 or spacing_x <= 0:
        raise ValueError("spacing must be positive")
    factors = [spacing_y / ISOTROPIC_MM, spacing_x / ISOTROPIC_MM]
    if image.ndim == 3:
        factors.append(1.0)
    return ndimage.zoom(np.asarray(image, dtype=np.float32), factors, order=order)


def resize_network(image: np.ndarray, size: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Map a slice to 512×512 with bilinear interpolation (Section 3.7.3)."""
    import cv2

    height, width = size
    if image.ndim == 2:
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_brain_mask(image: np.ndarray, brain_mask: np.ndarray | None) -> np.ndarray:
    """Apply skull-stripping when a brain mask is supplied.

    Section 3.5 requires skull-stripping and does not name the algorithm.
    This function applies an externally computed mask. It does not invent one.
    """
    if brain_mask is None:
        return image
    mask = np.asarray(brain_mask) > 0
    output = np.asarray(image, dtype=np.float32).copy()
    output[~mask] = 0
    return output


def rotate_bounded(image: np.ndarray, max_degrees: float = 15.0, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = np.random.default_rng() if rng is None else rng
    angle = float(rng.uniform(-max_degrees, max_degrees))
    return ndimage.rotate(image, angle, reshape=False, order=1, mode="reflect")


def bidirectional_flip(image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = np.random.default_rng() if rng is None else rng
    output = image
    if rng.random() < 0.5:
        output = np.flip(output, axis=1)
    if rng.random() < 0.5:
        output = np.flip(output, axis=0)
    return np.ascontiguousarray(output)


def elastic_deform(image: np.ndarray, alpha: float = 8.0, sigma: float = 4.0, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = np.random.default_rng() if rng is None else rng
    height, width = image.shape[:2]
    dx = ndimage.gaussian_filter(rng.normal(size=(height, width)), sigma) * alpha
    dy = ndimage.gaussian_filter(rng.normal(size=(height, width)), sigma) * alpha
    grid_y, grid_x = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")
    coordinates = np.vstack(((grid_y + dy).ravel(), (grid_x + dx).ravel()))
    if image.ndim == 2:
        warped = ndimage.map_coordinates(image, coordinates, order=1, mode="reflect")
        return warped.reshape(height, width).astype(np.float32)
    channels = [
        ndimage.map_coordinates(image[..., channel], coordinates, order=1, mode="reflect").reshape(height, width)
        for channel in range(image.shape[2])
    ]
    return np.stack(channels, axis=-1).astype(np.float32)


def augment_training_slice(image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Online augmentation from Section 3.5: ±15° rotation, flips, elastic deformation."""
    rng = np.random.default_rng() if rng is None else rng
    warped = elastic_deform(image, rng=rng)
    rotated = rotate_bounded(warped, max_degrees=15.0, rng=rng)
    return bidirectional_flip(rotated, rng=rng)


def smote_resample(features: np.ndarray, labels: np.ndarray, random_state: int = 0):
    """SMOTE for the SARTAJ minority classes during batch construction (Section 3.5).

    The manuscript states that SARTAJ pituitary cases number 74 and that SMOTE
    is applied while building mini-batches. Callers pass the feature matrix
    used for that batch, not a claim that SMOTE changes the raw DICOM archive.
    """
    from imblearn.over_sampling import SMOTE

    features = np.asarray(features)
    labels = np.asarray(labels)
    if features.ndim != 2:
        raise ValueError("SMOTE expects a 2D feature matrix")
    minority = int(np.min(np.bincount(labels.astype(int))))
    if minority < 2:
        raise ValueError("SMOTE requires at least two samples in every class present in the batch")
    sampler = SMOTE(random_state=random_state, k_neighbors=min(5, minority - 1))
    return sampler.fit_resample(features, labels)


def prepare_slice(
    image: np.ndarray,
    spacing_yx: tuple[float, float] | None = None,
    brain_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Isotropic resampling, 512×512 bilinear resize, optional skull strip, then z-score."""
    working = np.asarray(image, dtype=np.float32)
    if spacing_yx is not None:
        working = resample_isotropic(working, spacing_yx)
    working = apply_brain_mask(working, brain_mask)
    working = resize_network(working)
    return zscore(working)
