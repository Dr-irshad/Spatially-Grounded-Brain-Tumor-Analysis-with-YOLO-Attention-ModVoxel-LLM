# Attention-Guided Multi-Scale Brain Tumor Detection and Ensemble Volumetric Segmentation for Hallucination-Suppressed MRI Diagnostic Reporting

**Manuscript title:** Attention-Guided Multi-Scale Brain Tumor Detection and Ensemble Volumetric Segmentation for Hallucination-Suppressed MRI Diagnostic Reporting

**Authors:** Muhammad Irshad Ibrahim, Umar Farooq, Sami Haider, Noman Sohail, Baig Faisal Nouman

**Status:** Under review

**Venue:** Biomedical Signal Processing and Control. No volume, issue, or publication year is listed until formal acceptance.

**Contact:** [irshad.ibrahim@mul.edu.pk](mailto:irshad.ibrahim@mul.edu.pk)

This repository is the reference implementation of that manuscript. The metrics below are the values reported in the submitted manuscript. This code locks the architecture and the training profile to those statements. It does not recompute them.

## Pipeline

MRI slice → isotropic 1 mm resampling and 512×512 z-score preprocessing → YOLO-Attention detection → four-backbone segmentation ensemble → 2D-to-3D volume → ModVoxel-7B with BGE-M3 RAG retrieval and closed-loop Recursive Refinement (R1 -> R_final).

## Reported results

These are the manuscript figures, copied here so the README and the paper use the same numbers.

### Detection and classification

97.07% recall and 97.70% top-1 classification accuracy across BRISC, GBM, and SARTAJ, with a +4.70% attention ablation gain (97.70% with attention, 93.00% without).

### SARTAJ domain shift

External hold-out metrics read Recall: 97.6% -> 96.4% and Accuracy: 98.1% -> 96.9%.

### Segmentation

0.905 volumetric Dice Similarity Coefficient (DSC) via the weighted 4-backbone ensemble (EfficientNet-B3 [0.32], Inception-ResNet [0.28], ResNet [0.22], DenseNet [0.18]).

### Clinical VLM evaluation

- Synoptic Template Text Overlap: BLEU-1 = 0.92 ± 0.03 (cumulative BLEU-4 = 0.64 ± 0.04)
- Hallucination Suppression Rate (HSR): 92.86% clinical HSR (13/14 contradictions suppressed on the 200-case stratified hold-out cohort) and 98.20% causal spatial fidelity under counterfactual spatial perturbation testing
- Downstream Diagnostic Consistency (`Diag.`): 0.95 (95.00%) diagnostic concordance evaluated via a frozen BioBERT clinical classifier

Equation (18) in `src/grounding.py` defines clinical HSR as suppressed contradictions divided by flagged contradictions. The percentages above are the reported outcomes, not values this script measures.

### Throughput and compute

30 FPS real-time inference under TensorRT FP16 acceleration (28.4 GMACs).

Component ablation. BLEU-1 is synoptic-template unigram overlap. `Diag.` is diagnostic concordance from the frozen BioBERT classifier. Causal spatial fidelity is the counterfactual spatial-perturbation result (98.20% for the full framework). Clinical HSR on the 200-case stratified hold-out is 92.86% (13/14) and is reported above, separately from this column.

| Configuration | Volumetric DSC | BLEU-1 | Diag. | Causal spatial fidelity (%) | FPS | Parameters |
| --- | --- | --- | --- | --- | --- | --- |
| Full framework | 0.905 | 0.92 | 0.95 | 98.20 | 30 | 142.4M |
| No ECA | 0.860 | 0.92 | 0.95 | 97.5 | 31 | 138.1M |
| No recursive refinement | 0.905 | 0.77 | 0.83 | 84.1 | 32 | 94.2M |
| No pruning / TensorRT | 0.895 | 0.92 | 0.95 | 98.0 | 22 | 142.4M |
| No data augmentation | 0.842 | 0.90 | 0.91 | 96.8 | 30 | 142.4M |

The vision stack is 28.4 GMACs against a 17.2 GMAC reference, a 39% density increase. The full framework has 142.4M parameters. Removing ECA drops volumetric DSC from 0.905 to 0.860.

## YOLO-Attention

`src/yolo_attention.py` is the upstream detector.

- Backbone maps P1–P5, with C2f blocks and SiLU / Darknet bottlenecks.
- SPFF runs three successive max-pools on P5 (Equation 10).
- Neck: Shuffle Attention, then GAM, then `Fa = σ(GAM(SA(Fb)))`, then C2f concatenation (Equations 4–5).
- ECA recalibrates the PANet outputs.
- PANet multi-task head predicts objectness, class, box, and a full-resolution mask.
- Composite loss in `src/losses.py` (Equation 14): BCE objectness + CE classification + CIoU box + Dice mask.

Equation (14) names the four loss weights and does not publish numeric λ values. The reference code uses 1.0 for each coefficient. Section 3.7.2 requires gradient clipping and does not publish the norm. The reference ceiling is 1.0.

## Segmentation ensemble

`src/ensemble_segmentation.py` combines four backbones with the learned weights from Section 3.3:

| Backbone | Weight |
| --- | --- |
| EfficientNet-B3 | 0.32 |
| Inception-ResNet | 0.28 |
| ResNet | 0.22 |
| DenseNet | 0.18 |

Only EfficientNet-B3 is given a depth in the manuscript. This code uses ImageNet-1k ResNet-50 and DenseNet-121, and an Inception-ResNet with factorized 1×7 and 7×1 filters. Those depths are identified in `configs/section_3_7.yaml` because the manuscript does not publish them.

`src/volumetric.py` implements Equation (13):

```text
Vol_3D = (Σ_k Σ_i Σ_j m_ij^(k) · Δx · Δy) · (Δz + δ)
```

Δx and Δy are pixel spacing, Δz is slice thickness, and δ is the inter-slice gap.

## ModVoxel-7B

`src/llm_integration.py` and `src/grounding.py` implement the downstream VLM and closed-loop Recursive Refinement (R1 -> R_final).

- Downstream VLM: ModVoxel-7B, a LoRA fine-tune of Llama-3-8B-Instruct (r=16, alpha=32, dropout=0.05) on 45,000 de-identified reports.
- Retrieval: BGE-M3 RAG retrieval (k=3, cosine similarity >= 0.78).
- Decoding: temperature T = 0.1, top-p = 0.9, max tokens = 512.
- Closed-loop Recursive Refinement (R1 -> R_final): `R1 = M(T(D))`, then `R_final = M(g(D, R1))`.
- Confidence threshold τ = 0.85. Scores below τ use hedged wording. If no detection reaches τ, the module returns the null report from Section 3.7.8.
- A numeric claim that differs from the vision JSON by more than 5% is sent back through `g`.
- The three axioms are spatial (atlas region of the box centroid), quantitative (volume from the segmentation mask), and confidence hedging.

Narrative generation loads a local LoRA adapter. The code does not download Llama weights and does not call a different language model. Randomly initialized vision weights are also refused: `infer` requires the YOLO-Attention and ensemble checkpoints.

The coordinate atlas in `src/grounding.py` enforces the spatial axiom. Section 3.7.5 does not publish the atlas coordinates. Replace it by passing a JSON file with a `regions` list to `load_atlas`.

## Training and deployment

`configs/section_3_7.yaml` and `src/config.py` store Section 3.7.

| Setting | Value |
| --- | --- |
| PyTorch | 2.1.2 |
| CUDA | 12.1 |
| OpenCV | 4.8 |
| Deployment | TensorRT FP16 |
| Hardware | 4× NVIDIA A100 80GB, NVLink, Ubuntu 22.04 |
| Input | 512×512, bilinear; isotropic 1 mm³, B-spline; z-score μ = 0, σ = 1 |
| Class imbalance | SMOTE on SARTAJ mini-batches (pituitary n = 74) |
| Augmentation | ±15° rotation, bidirectional flips, elastic deformation |
| Epochs | 100 (manuscript wall-clock about 14.5 h) |
| Optimizer | AdamW, lr = 1e-3, weight decay = 5e-4 |
| Scheduler | cosine annealing |
| Early stopping | patience 10 |
| Batch size | 16 per GPU, 64 global; batch size 1 for latency / 30 FPS |
| Initialization | ImageNet-1k |

Datasets in Table 1: BRISC 6,000; GBM ensemble 566; SARTAJ 394; total 6,960. Internal patient-level 80/20 split of BRISC+GBM, with 5,253 training scans and 5-fold cross-validation. SARTAJ is the external hold-out.

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m src.self_check
```

`src/train.py` exposes `fit()` with that optimizer, scheduler, clipping, and early stopping. It does not ship the training images and it does not write placeholder metrics. `src/export_tensorrt.py` builds the FP16 engine used for the batch-size-1 latency setting. TensorRT itself comes from the NVIDIA CUDA 12.1 build.

Checkpoints, when available, belong in:

- `weights/yolo_attention.pt`
- `weights/segmentation_ensemble.pt`
- `weights/modvoxel_7b/` (LoRA adapter directory)

## Layout

| Path | Role |
| --- | --- |
| `src/yolo_attention.py` | P1–P5, C2f, SPFF, SA, GAM, ECA, PANet head |
| `src/attention.py` | SA, GAM, ECA |
| `src/losses.py` | BCE + CE + CIoU + Dice |
| `src/ensemble_segmentation.py` | four-backbone weighted ensemble, volumetric DSC 0.905 |
| `src/volumetric.py` | Equation (13) |
| `src/preprocessing.py` | resampling, 512×512, z-score, SMOTE, augmentation |
| `src/llm_integration.py` | ModVoxel-7B, LoRA, BGE-M3 RAG (k=3, cosine similarity >= 0.78) |
| `src/grounding.py` | axioms, closed-loop Recursive Refinement (R1 -> R_final), clinical HSR |
| `src/export_tensorrt.py` | TensorRT FP16, 30 FPS, 28.4 GMACs |
| `src/train.py` | Section 3.7.2 loop |
| `configs/section_3_7.yaml` | locked hyperparameters and reported metrics |

This README does not embed figures, so there are no image paths to resolve. Checkpoint paths under `weights/` are relative to the repository root.

## Intended use

Research reference only. Outputs are not a diagnosis and are not a substitute for a radiologist.

## Citation

Ibrahim, M. I., Farooq, U., Haider, S., Sohail, N., & Nouman, B. F. (under review). *Attention-Guided Multi-Scale Brain Tumor Detection and Ensemble Volumetric Segmentation for Hallucination-Suppressed MRI Diagnostic Reporting*. Submitted to Biomedical Signal Processing and Control.

## License

MIT. Datasets and third-party weights keep their own licenses.
