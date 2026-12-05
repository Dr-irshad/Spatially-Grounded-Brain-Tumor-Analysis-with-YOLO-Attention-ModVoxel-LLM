"""YOLO-Attention detection, volumetric ensemble segmentation, and ModVoxel-7B.

ModVoxel-7B is a LoRA fine-tune of Llama-3-8B-Instruct (r=16, alpha=32,
dropout=0.05) with BGE-M3 RAG retrieval (k=3, cosine similarity >= 0.78)
and closed-loop Recursive Refinement (R1 -> R_final).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import CHECKPOINT, CLASS_NAMES, ENSEMBLE_CHECKPOINT, INPUT_SIZE, MODVOXEL_CHECKPOINT
from .ensemble_segmentation import SegmentationEnsemble
from .grounding import detection_record, load_atlas
from .llm_integration import ModVoxel
from .preprocessing import prepare_slice
from .volumetric import volume_cm3
from .yolo_attention import YOLOAttention


class YOLOAttentionModVoxelPipeline:
    """Inference wrapper. Clinical text is produced only when ModVoxel weights are loaded."""

    def __init__(self, atlas_path: str | None = None, pretrained_backbones: bool = False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector = YOLOAttention().to(self.device)
        self.segmenter = SegmentationEnsemble(pretrained=pretrained_backbones).to(self.device)
        self.modvoxel = ModVoxel()
        self.atlas = load_atlas(atlas_path)
        self.detector_loaded = False
        self.segmenter_loaded = False

    def load_detector(self, path: str | Path = CHECKPOINT) -> None:
        checkpoint = Path(path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"YOLO-Attention checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location=self.device)
        self.detector.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        self.detector.eval()
        self.detector_loaded = True

    def load_segmenter(self, path: str | Path = ENSEMBLE_CHECKPOINT) -> None:
        checkpoint = Path(path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Segmentation ensemble checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location=self.device)
        self.segmenter.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        self.segmenter.eval()
        self.segmenter_loaded = True

    def load_modvoxel(self, path: str | Path = MODVOXEL_CHECKPOINT) -> None:
        checkpoint = Path(path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"ModVoxel-7B adapter directory not found: {checkpoint}")
        self.modvoxel.load(str(checkpoint))

    def preprocess(self, image: np.ndarray, spacing_yx: tuple[float, float] | None = None, brain_mask: np.ndarray | None = None) -> np.ndarray:
        prepared = prepare_slice(image, spacing_yx=spacing_yx, brain_mask=brain_mask)
        if prepared.shape[0] != INPUT_SIZE[0] or prepared.shape[1] != INPUT_SIZE[1]:
            raise RuntimeError("preprocessing did not produce a 512×512 slice")
        return prepared

    @torch.inference_mode()
    def infer(self, image: np.ndarray, spacing: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.0)) -> dict:
        """Run the vision stack. Requires loaded detector and segmenter checkpoints."""
        if not self.detector_loaded or not self.segmenter_loaded:
            raise RuntimeError(
                "Refusing to emit detections from randomly initialized weights. "
                "Load the YOLO-Attention and segmentation checkpoints first."
            )
        tensor = self._to_tensor(image)
        detection = self.detector(tensor)
        mask_logits = self.segmenter(tensor)
        mask = (torch.sigmoid(mask_logits)[0, 0] > 0.5).cpu().numpy()
        dx, dy, dz, gap = spacing
        volume = volume_cm3(mask, dx, dy, dz, gap)
        detections = self._decode(detection, volume, image.shape[:2])
        records = [detection_record(item, image.shape[:2], self.atlas) for item in detections]
        return {"mask": mask, "volume_cm3": volume, "detections": records, "spacing_mm": {"dx": dx, "dy": dy, "dz": dz, "gap": gap}}

    def report(self, records: list[dict], retrieved_text: str = "") -> dict:
        if self.modvoxel.model is None:
            raise RuntimeError("ModVoxel-7B is not loaded. No narrative will be generated from a substitute model.")
        return self.modvoxel.refine(records, retrieved_text=retrieved_text)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def _decode(self, outputs: dict, volume: float, image_size: tuple[int, int]) -> list[dict]:
        height, width = image_size
        found = []
        for head in outputs["heads"]:
            scores = torch.sigmoid(head["obj"][0, 0])
            labels = torch.argmax(head["cls"][0], dim=0)
            boxes = head["boxes"][0]
            peaks = (scores > 0.5).nonzero(as_tuple=False)
            for point in peaks:
                y_index, x_index = int(point[0]), int(point[1])
                score = float(scores[y_index, x_index])
                label = int(labels[y_index, x_index])
                box = boxes[y_index, x_index].detach().cpu().numpy()
                x1, y1, x2, y2 = [float(np.clip(value, 0, limit)) for value, limit in zip(box, (width, height, width, height))]
                found.append(
                    {
                        "class": CLASS_NAMES[label],
                        "score": score,
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "volume_cm3": volume,
                    }
                )
        found.sort(key=lambda item: item["score"], reverse=True)
        return found[:10]
