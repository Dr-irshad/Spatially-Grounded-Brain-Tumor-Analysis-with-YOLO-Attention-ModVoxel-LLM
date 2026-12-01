"""Checks that the reference code still matches the manuscript constants and formulas."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch

from .config import (
    BATCH_SIZE_PER_GPU,
    CLASS_NAMES,
    CONFIDENCE_TAU,
    CUDA,
    ENSEMBLE_WEIGHTS,
    EPOCHS,
    EVAL_BATCH_SIZE,
    GLOBAL_BATCH_SIZE,
    GPU_COUNT,
    INPUT_SIZE,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MAX_TOKENS,
    OPENCV,
    PYTORCH,
    RAG_GAMMA,
    RAG_TOP_K,
    TEMPERATURE,
    TOP_P,
    WEIGHT_DECAY,
)
from .ensemble_segmentation import SegmentationEnsemble
from .grounding import hallucination_suppression_rate, numeric_violations, recursive_refine, region_at
from .llm_integration import cosine_topk
from .losses import composite_loss
from .preprocessing import prepare_slice, zscore
from .volumetric import volume_mm3
from .yolo_attention import YOLOAttention

ROOT = Path(__file__).resolve().parents[1]


def _assert_constants() -> None:
    assert PYTORCH == "2.1.2"
    assert CUDA == "12.1"
    assert OPENCV == "4.8"
    assert INPUT_SIZE == (512, 512)
    assert EPOCHS == 100
    assert LEARNING_RATE == 1e-3
    assert WEIGHT_DECAY == 5e-4
    assert BATCH_SIZE_PER_GPU == 16
    assert GLOBAL_BATCH_SIZE == 64
    assert GPU_COUNT == 4
    assert EVAL_BATCH_SIZE == 1
    assert CLASS_NAMES == ("glioma", "meningioma", "pituitary")
    assert ENSEMBLE_WEIGHTS == {
        "efficientnet_b3": 0.32,
        "inception_resnet": 0.28,
        "resnet": 0.22,
        "densenet": 0.18,
    }
    assert abs(sum(ENSEMBLE_WEIGHTS.values()) - 1.0) < 1e-8
    assert (LORA_R, LORA_ALPHA, LORA_DROPOUT) == (16, 32, 0.05)
    assert RAG_TOP_K == 3 and RAG_GAMMA == 0.78
    assert (TEMPERATURE, TOP_P, MAX_TOKENS, CONFIDENCE_TAU) == (0.1, 0.9, 512, 0.85)


def _assert_sources_do_not_name_removed_models() -> None:
    banned = ("deepseek", "yolov8")
    for path in ROOT.joinpath("src").rglob("*.py"):
        if path.name == "self_check.py":
            continue
        text = path.read_text(encoding="utf-8").lower()
        for token in banned:
            if token in text:
                raise AssertionError(f"{path} still mentions {token}")
    readme = ROOT.joinpath("README.md").read_text(encoding="utf-8").lower()
    for token in banned:
        if token in readme:
            raise AssertionError(f"README still mentions {token}")


def _assert_volume_and_retrieval() -> None:
    masks = np.zeros((2, 4, 4), dtype=np.uint8)
    masks[0, :2, :2] = 1
    masks[1, 0, :] = 1
    # 4 + 4 positive pixels, dx = dy = 0.5, dz = 1, gap = 1 -> (8 * 0.25) * 2 = 4
    assert volume_mm3(masks, dx=0.5, dy=0.5, dz=1.0, gap=1.0) == 4.0
    standardized = zscore(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert abs(float(standardized.mean())) < 1e-5
    assert abs(float(standardized.std()) - 1.0) < 1e-5
    query = np.array([1.0, 0.0], dtype=np.float32)
    corpus = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    hits = cosine_topk(query, corpus, k=3, gamma=0.78)
    assert hits[0][0] == 0 and hits[0][1] > 0.99
    assert all(score >= 0.78 for _, score in hits)
    assert abs(hallucination_suppression_rate(13, 14) - (13 / 14 * 100)) < 1e-6
    assert region_at(0.2, 0.1) == "left frontal lobe"


def _assert_protocol() -> None:
    records = [
        {
            "class": "glioma",
            "bbox_xywh": [10, 10, 20, 20],
            "bbox_xyxy": [10, 10, 30, 30],
            "score": 0.91,
            "atlas_region": "left frontal lobe",
            "volume_cm3": 1.2,
            "hedge": False,
            "centroid_normalized": [0.2, 0.1],
        }
    ]

    def generate(prompt: str) -> str:
        return "Glioma in the left frontal lobe, volume 1.20 cm3."

    result = recursive_refine(records, generate)
    assert result["abstained"] is False
    assert result["R1"] and result["R_final"]
    assert numeric_violations("volume 9.00 cm3", records) == [9.0]
    low = [dict(records[0], score=0.4)]
    assert recursive_refine(low, generate)["abstained"] is True


def _assert_detector_and_loss() -> None:
    torch.manual_seed(0)
    model = YOLOAttention()
    model.eval()
    sample = torch.zeros(1, 3, 128, 128)
    outputs = model(sample)
    assert set(outputs["pyramid"]) == {"P1", "P2", "P3", "P4", "P5"}
    assert outputs["mask"].shape == (1, 1, 128, 128)
    assert [head["stride"] for head in outputs["heads"]] == [8, 16, 32]
    targets = {
        "boxes": [torch.tensor([[32.0, 32.0, 64.0, 64.0]])],
        "labels": [torch.tensor([0])],
        "masks": torch.zeros(1, 1, 128, 128),
    }
    targets["masks"][0, 0, 32:64, 32:64] = 1
    losses = composite_loss(outputs, targets)
    assert torch.isfinite(losses["loss"])
    assert set(losses) == {"loss", "bce", "ce", "ciou", "dice"}


def _assert_ensemble_shapes() -> None:
    ensemble = SegmentationEnsemble(pretrained=False)
    ensemble.eval()
    logits = ensemble(torch.zeros(1, 3, 64, 64))
    assert logits.shape == (1, 1, 64, 64)
    prepared = prepare_slice(np.zeros((32, 40), dtype=np.float32), spacing_yx=(1.0, 1.0))
    assert prepared.shape == INPUT_SIZE


def main() -> None:
    _assert_constants()
    _assert_sources_do_not_name_removed_models()
    _assert_volume_and_retrieval()
    _assert_protocol()
    _assert_detector_and_loss()
    _assert_ensemble_shapes()
    for path in ROOT.joinpath("src").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"))
    print("self-check passed")


if __name__ == "__main__":
    main()
