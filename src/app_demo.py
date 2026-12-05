"""Streamlit viewer. It does not invent a report when checkpoints are absent."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG, MANUSCRIPT_STATUS, MANUSCRIPT_TITLE, MANUSCRIPT_VENUE, MODVOXEL_NAME
from src.model_pipeline import YOLOAttentionModVoxelPipeline
from src.utils.visualization import draw_detections

st.set_page_config(page_title="ModVoxel-7B MRI reporting", layout="wide")
st.title(MANUSCRIPT_TITLE)
st.caption(
    "YOLO-Attention detection, four-backbone volumetric ensemble segmentation, and "
    f"{MODVOXEL_NAME} with closed-loop Recursive Refinement (R1 -> R_final). "
    f"{MANUSCRIPT_STATUS} at {MANUSCRIPT_VENUE}. Not a diagnostic device."
)

uploaded = st.file_uploader("MRI slice", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a slice to run preprocessing. Detection and reporting stay off until checkpoints are loaded.")
    st.json(
        {
            "input": CFG["input"]["resolution"],
            "ensemble_weights": CFG["ensemble"]["weights"],
            "modvoxel": {
                "base": CFG["modvoxel"]["base_backbone"],
                "lora_r": CFG["modvoxel"]["lora_r"],
                "lora_alpha": CFG["modvoxel"]["lora_alpha"],
                "lora_dropout": CFG["modvoxel"]["lora_dropout"],
                "temperature": CFG["modvoxel"]["temperature"],
                "top_p": CFG["modvoxel"]["top_p"],
                "max_tokens": CFG["modvoxel"]["max_tokens"],
                "rag_k": CFG["modvoxel"]["rag_k"],
                "rag_gamma": CFG["modvoxel"]["rag_gamma"],
                "tau": CFG["modvoxel"]["confidence_tau"],
            },
        }
    )
else:
    import cv2

    payload = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None:
        st.error("The file could not be decoded as an image.")
    else:
        pipeline = YOLOAttentionModVoxelPipeline()
        prepared = pipeline.preprocess(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        st.image(image, caption="Uploaded slice", use_container_width=True)
        st.write(f"Preprocessed array: {prepared.shape}, mean {prepared.mean():.4f}, std {prepared.std():.4f}")
        try:
            pipeline.load_detector()
            pipeline.load_segmenter()
            result = pipeline.infer(prepared)
            canvas = draw_detections(
                cv2.resize(image, (prepared.shape[1], prepared.shape[0])),
                result["detections"],
                result["mask"],
            )
            st.image(canvas, caption="Detections", use_container_width=True)
            st.json(result["detections"])
            pipeline.load_modvoxel()
            st.write(pipeline.report(result["detections"])["R_final"])
        except (FileNotFoundError, RuntimeError) as error:
            st.warning(str(error))
