"""Manuscript-locked configuration (Section 3.7 and related architecture claims)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "section_3_7.yaml"

with CONFIG_PATH.open(encoding="utf-8") as _handle:
    CFG = yaml.safe_load(_handle)

PYTORCH = CFG["software"]["pytorch"]
TORCHVISION = CFG["software"]["torchvision"]
CUDA = CFG["software"]["cuda"]
OPENCV = CFG["software"]["opencv"]
TENSORRT_PRECISION = CFG["software"]["tensorrt_precision"]

INPUT_SIZE = tuple(CFG["input"]["resolution"])
ISOTROPIC_MM = float(CFG["input"]["isotropic_mm"])
ZSCORE_MEAN = float(CFG["input"]["zscore_mean"])
ZSCORE_STD = float(CFG["input"]["zscore_std"])

EPOCHS = int(CFG["optimization"]["epochs"])
LEARNING_RATE = float(CFG["optimization"]["lr"])
WEIGHT_DECAY = float(CFG["optimization"]["weight_decay"])
EARLY_STOPPING_PATIENCE = int(CFG["optimization"]["early_stopping_patience"])
BATCH_SIZE_PER_GPU = int(CFG["optimization"]["batch_size_per_gpu"])
GLOBAL_BATCH_SIZE = int(CFG["optimization"]["global_batch_size"])
EVAL_BATCH_SIZE = int(CFG["optimization"]["eval_batch_size"])
TARGET_FPS = int(CFG["optimization"]["target_fps"])
GRADIENT_CLIP_NORM = float(CFG["optimization"]["gradient_clip_norm"])
GPU_COUNT = int(CFG["hardware"]["gpus"])

LAMBDA_OBJ = float(CFG["loss"]["lambda_obj"])
LAMBDA_CLS = float(CFG["loss"]["lambda_cls"])
LAMBDA_BOX = float(CFG["loss"]["lambda_box"])
LAMBDA_DICE = float(CFG["loss"]["lambda_dice"])

CLASS_NAMES = tuple(CFG["detection"]["classes"])
NUM_CLASSES = len(CLASS_NAMES)

ENSEMBLE_WEIGHTS = {name: float(weight) for name, weight in CFG["ensemble"]["weights"].items()}

MODVOXEL_NAME = CFG["modvoxel"]["name"]
MODVOXEL_BASE = CFG["modvoxel"]["base_backbone"]
LORA_R = int(CFG["modvoxel"]["lora_r"])
LORA_ALPHA = int(CFG["modvoxel"]["lora_alpha"])
LORA_DROPOUT = float(CFG["modvoxel"]["lora_dropout"])
RAG_ENCODER = CFG["modvoxel"]["rag_encoder"]
RAG_TOP_K = int(CFG["modvoxel"]["rag_k"])
RAG_GAMMA = float(CFG["modvoxel"]["rag_gamma"])
TEMPERATURE = float(CFG["modvoxel"]["temperature"])
TOP_P = float(CFG["modvoxel"]["top_p"])
MAX_TOKENS = int(CFG["modvoxel"]["max_tokens"])
CONFIDENCE_TAU = float(CFG["modvoxel"]["confidence_tau"])
NUMERIC_TOLERANCE = float(CFG["modvoxel"]["numeric_tolerance"])

CHECKPOINT = ROOT / "weights" / "yolo_attention.pt"
ENSEMBLE_CHECKPOINT = ROOT / "weights" / "segmentation_ensemble.pt"
MODVOXEL_CHECKPOINT = ROOT / "weights" / "modvoxel_7b"
