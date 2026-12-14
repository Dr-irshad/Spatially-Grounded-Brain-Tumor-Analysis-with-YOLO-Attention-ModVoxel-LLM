"""Manuscript-locked configuration.

Reported metrics match the manuscript prepared for Medical & Biological
Engineering & Computing. Recall 97.07%, top-1 accuracy 97.70%, and Dice
0.905 are 5-fold means on the 5,253-scan BRISC+GBM training partition.
They are not the 1,313-scan internal test and not the 394-scan SARTAJ
test. The downstream model is ModVoxel-7B.
"""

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

MANUSCRIPT_TITLE = CFG["manuscript"]["title"]
MANUSCRIPT_STATUS = CFG["manuscript"]["status"]
MANUSCRIPT_VENUE = CFG["manuscript"]["venue"]
CONTACT_EMAIL = CFG["manuscript"]["contact"]

_REPORTED = CFG["manuscript_reported"]
RECALL = float(_REPORTED["recall"])
TOP1_CLASSIFICATION_ACCURACY = float(_REPORTED["top1_classification_accuracy"])
ATTENTION_ABLATION_GAIN = float(_REPORTED["attention_ablation_gain"])
ACCURACY_WITHOUT_ATTENTION = float(_REPORTED["accuracy_without_attention"])
SARTAJ_RECALL_INTERNAL = float(_REPORTED["sartaj_recall_internal"])
SARTAJ_RECALL_EXTERNAL = float(_REPORTED["sartaj_recall_external"])
SARTAJ_ACCURACY_INTERNAL = float(_REPORTED["sartaj_accuracy_internal"])
SARTAJ_ACCURACY_EXTERNAL = float(_REPORTED["sartaj_accuracy_external"])
VOLUMETRIC_DSC = float(_REPORTED["volumetric_dsc"])
BLEU_1 = float(_REPORTED["bleu_1"])
BLEU_1_STD = float(_REPORTED["bleu_1_std"])
BLEU_4 = float(_REPORTED["bleu_4"])
BLEU_4_STD = float(_REPORTED["bleu_4_std"])
CLINICAL_HSR_SUPPRESSED = int(_REPORTED["clinical_hsr_contradictions_suppressed"])
CLINICAL_HSR_FLAGGED = int(_REPORTED["clinical_hsr_contradictions_flagged"])
HOLDOUT_COHORT_CASES = int(_REPORTED["holdout_cohort_cases"])
CAUSAL_SPATIAL_FIDELITY = float(_REPORTED["causal_spatial_fidelity"])
DIAGNOSTIC_CONSISTENCY = float(_REPORTED["diagnostic_consistency"])
DIAGNOSTIC_EVALUATOR = _REPORTED["diagnostic_evaluator"]
GMACS = float(_REPORTED["gmacs"])
