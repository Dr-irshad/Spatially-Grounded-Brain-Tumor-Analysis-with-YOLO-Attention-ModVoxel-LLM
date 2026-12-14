"""Grounding axioms and closed-loop Recursive Refinement (R1 -> R_final).

The 200-report audit contained 14 unsupported statements, of which 13 were
removed. That is a count, not a published rate. A deliberate change of side,
lobe, or volume was followed in 98.20% of trials. A frozen BioBERT classifier
agreed with the reference subtype on 0.95 of those reports. Synoptic template
overlap is BLEU-1 = 0.92 ± 0.03 (cumulative BLEU-4 = 0.64 ± 0.04).
"""

from __future__ import annotations

import json
import re
from typing import Callable

from .config import CONFIDENCE_TAU, NUMERIC_TOLERANCE

NULL_REPORT = (
    "No target detection satisfies the confidence criterion (s_i >= 0.85). "
    "Direct clinical correlation is recommended."
)

# Schematic axial regions. Section 3.7.5 requires a pre-registered atlas and does
# not publish its coordinates. Set atlas_path to a JSON file with "regions" to
# replace this interface. Each region uses normalized image coordinates.
DEFAULT_ATLAS = (
    {"name": "right frontal lobe", "x_min": 0.50, "x_max": 1.00, "y_min": 0.00, "y_max": 0.35},
    {"name": "left frontal lobe", "x_min": 0.00, "x_max": 0.50, "y_min": 0.00, "y_max": 0.35},
    {"name": "right parietal lobe", "x_min": 0.50, "x_max": 1.00, "y_min": 0.35, "y_max": 0.55},
    {"name": "left parietal lobe", "x_min": 0.00, "x_max": 0.50, "y_min": 0.35, "y_max": 0.55},
    {"name": "right temporal lobe", "x_min": 0.50, "x_max": 1.00, "y_min": 0.55, "y_max": 0.85},
    {"name": "left temporal lobe", "x_min": 0.00, "x_max": 0.50, "y_min": 0.55, "y_max": 0.85},
    {"name": "sellar region", "x_min": 0.40, "x_max": 0.60, "y_min": 0.42, "y_max": 0.62},
    {"name": "posterior fossa", "x_min": 0.25, "x_max": 0.75, "y_min": 0.85, "y_max": 1.00},
)

_LOCATION_WORDS = (
    "frontal",
    "parietal",
    "temporal",
    "occipital",
    "sellar",
    "cerebellar",
    "posterior fossa",
    "left",
    "right",
)
_VOLUME_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(?:cm3|cm³|cc)", re.IGNORECASE)


def load_atlas(path: str | None = None) -> tuple[dict, ...]:
    if path is None:
        return DEFAULT_ATLAS
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(payload["regions"])


def region_at(x_norm: float, y_norm: float, atlas: tuple[dict, ...] = DEFAULT_ATLAS) -> str | None:
    """Return the atlas region that contains the box centroid, if any."""
    matches = [
        region["name"]
        for region in atlas
        if region["x_min"] <= x_norm <= region["x_max"] and region["y_min"] <= y_norm <= region["y_max"]
    ]
    if not matches:
        return None
    # Prefer the smaller region when the sellar window overlaps a lobe.
    matches.sort(key=lambda name: _area(name, atlas))
    return matches[0]


def _area(name: str, atlas: tuple[dict, ...]) -> float:
    region = next(item for item in atlas if item["name"] == name)
    return (region["x_max"] - region["x_min"]) * (region["y_max"] - region["y_min"])


def xyxy_to_xywh(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def detection_record(detection: dict, image_size: tuple[int, int], atlas: tuple[dict, ...] = DEFAULT_ATLAS) -> dict:
    """Vision-to-language record used by the three grounding axioms."""
    x1, y1, x2, y2 = [float(value) for value in detection["bbox_xyxy"]]
    height, width = image_size
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    region = region_at(cx, cy, atlas)
    score = float(detection["score"])
    return {
        "class": detection["class"],
        "bbox_xywh": xyxy_to_xywh([x1, y1, x2, y2]),
        "bbox_xyxy": [x1, y1, x2, y2],
        "score": score,
        "centroid_normalized": [cx, cy],
        "atlas_region": region,
        "volume_cm3": float(detection["volume_cm3"]),
        "hedge": score < CONFIDENCE_TAU,
    }


def prompt_from_detections(records: list[dict]) -> str:
    """T(D): the first-pass prompt. Only atlas-backed fields are included."""
    payload = []
    for record in records:
        payload.append(
            {
                "class": record["class"],
                "bbox_xywh": record["bbox_xywh"],
                "bbox_xyxy": record["bbox_xyxy"],
                "score": record["score"],
                "atlas_region": record["atlas_region"],
                "volume_cm3": record["volume_cm3"],
                "hedge": record["hedge"],
            }
        )
    return (
        "Write a brain-tumor imaging note from this evidence JSON only. "
        "Do not add a location, volume, or diagnosis that is absent from the JSON. "
        "If hedge is true, use non-definitive wording such as 'suggestive of'.\n"
        f"EVIDENCE:\n{json.dumps(payload)}"
    )


def g(records: list[dict], draft: str) -> str:
    """g(D, R1): spatial, quantitative, and confidence constraints for the second pass."""
    allowed = sorted({record["atlas_region"] for record in records if record["atlas_region"]})
    return (
        "Revise the draft so that it satisfies three grounding axioms.\n"
        "1. Spatial: anatomical locations may only be the atlas regions listed in the evidence.\n"
        "2. Quantitative: volumes must match volume_cm3 within 5 percent.\n"
        "3. Confidence: if hedge is true or score < 0.85, use non-definitive wording.\n"
        f"Allowed atlas regions: {allowed}\n"
        f"EVIDENCE:\n{json.dumps(records)}\n"
        f"DRAFT:\n{draft}"
    )


def numeric_violations(text: str, records: list[dict], tolerance: float = NUMERIC_TOLERANCE) -> list[float]:
    """Return volume numbers whose relative error against the evidence exceeds 5%."""
    evidence = [float(record["volume_cm3"]) for record in records]
    violations = []
    for match in _VOLUME_PATTERN.findall(text or ""):
        value = float(match)
        if not evidence:
            violations.append(value)
            continue
        closest = min(abs(value - target) / max(abs(target), 1e-8) for target in evidence)
        if closest > tolerance:
            violations.append(value)
    return violations


def spatial_violations(text: str, records: list[dict]) -> list[str]:
    """Flag location language that is not the centroid's atlas region."""
    allowed = {record["atlas_region"] for record in records if record["atlas_region"]}
    lowered = (text or "").lower()
    flagged = []
    for region in DEFAULT_ATLAS:
        name = region["name"]
        if name in lowered and name not in allowed:
            flagged.append(name)
    if "occipital" in lowered and not any("occipital" in name for name in allowed):
        flagged.append("occipital")
    return flagged


def hallucination_suppression_rate(suppressed: int, flagged: int) -> float:
    """Equation (18): HSR = H_suppressed / H_total_flagged × 100.

    The 200-report audit reports 14 unsupported statements, of which 13 were
    removed. The manuscript keeps those figures as counts and does not publish
    the ratio as a rate.
    """
    if flagged <= 0:
        raise ValueError("H_total_flagged must be positive")
    if suppressed < 0 or suppressed > flagged:
        raise ValueError("suppressed count must lie between 0 and flagged")
    return 100.0 * suppressed / flagged


def recursive_refine(
    records: list[dict],
    generate: Callable[[str], str],
    max_numeric_corrections: int = 1,
) -> dict:
    """Closed-loop Recursive Refinement (R1 -> R_final). Abstain when every score is below τ."""
    if not records or not any(record["score"] >= CONFIDENCE_TAU for record in records):
        return {"R1": None, "R_final": NULL_REPORT, "abstained": True, "numeric_violations": []}
    first = generate(prompt_from_detections(records))
    final = generate(g(records, first))
    violations = numeric_violations(final, records)
    corrections = 0
    while violations and corrections < max_numeric_corrections:
        final = generate(
            g(records, final)
            + "\nNumeric volume claims differ from the evidence by more than 5 percent. Replace them."
        )
        corrections += 1
        violations = numeric_violations(final, records)
    return {
        "R1": first,
        "R_final": final,
        "abstained": False,
        "numeric_violations": violations,
        "spatial_violations": spatial_violations(final, records),
    }
