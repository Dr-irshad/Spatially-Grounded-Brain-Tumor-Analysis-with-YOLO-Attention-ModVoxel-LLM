"""ModVoxel-7B: LoRA fine-tuned Llama-3-8B-Instruct (r=16, alpha=32, dropout=0.05).

Retrieval is BGE-M3 RAG (k=3, cosine similarity >= 0.78). Generation uses
closed-loop Recursive Refinement (R1 -> R_final).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MAX_TOKENS,
    MODVOXEL_BASE,
    MODVOXEL_NAME,
    RAG_ENCODER,
    RAG_GAMMA,
    RAG_TOP_K,
    TEMPERATURE,
    TOP_P,
)
from .grounding import g, prompt_from_detections, recursive_refine


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = LORA_R
    alpha: int = LORA_ALPHA
    dropout: float = LORA_DROPOUT
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


def cosine_topk(query: np.ndarray, corpus: np.ndarray, k: int = RAG_TOP_K, gamma: float = RAG_GAMMA) -> list[tuple[int, float]]:
    """BGE-M3 RAG retrieval: top-k cosine similarity, dropping scores below 0.78."""
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    matrix = np.asarray(corpus, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError("corpus must be (N, D) and match the query dimension")
    query_norm = query / (np.linalg.norm(query) + 1e-8)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    scores = matrix_norm @ query_norm
    order = np.argsort(-scores)[:k]
    return [(int(index), float(scores[index])) for index in order if scores[index] >= gamma]


class ModVoxel:
    """Downstream VLM. Narrative generation requires a local ModVoxel-7B checkpoint.

    ModVoxel-7B is Llama-3-8B-Instruct fine-tuned with LoRA (r=16, alpha=32,
    dropout=0.05). Retrieval is BGE-M3 RAG (k=3, cosine similarity >= 0.78).
    `refine` runs closed-loop Recursive Refinement (R1 -> R_final). This class
    does not download weights and does not substitute another language model.
    """

    def __init__(self):
        self.name = MODVOXEL_NAME
        self.base_backbone = MODVOXEL_BASE
        self.lora = LoRAConfig()
        self.temperature = TEMPERATURE
        self.top_p = TOP_P
        self.max_tokens = MAX_TOKENS
        self.rag_encoder_name = RAG_ENCODER
        self.rag_k = RAG_TOP_K
        self.rag_gamma = RAG_GAMMA
        self.model = None
        self.tokenizer = None

    def load(self, adapter_dir: str) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
        base = AutoModelForCausalLM.from_pretrained(
            self.base_backbone,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()

    def retrieve(self, query: np.ndarray, corpus: np.ndarray) -> list[tuple[int, float]]:
        return cosine_topk(query, corpus, k=self.rag_k, gamma=self.rag_gamma)

    def generate(self, prompt: str, retrieved_text: str = "") -> str:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "ModVoxel-7B weights are not loaded. "
                "Provide a LoRA adapter trained from Llama-3-8B-Instruct."
            )
        import torch

        full_prompt = prompt if not retrieved_text else f"RETRIEVED GUIDELINES:\n{retrieved_text}\n\n{prompt}"
        messages = [{"role": "user", "content": full_prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=self.max_tokens,
            )
        generated = output[0, input_ids.shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def refine(self, records: list[dict], retrieved_text: str = "") -> dict:
        def _generate(prompt: str) -> str:
            text = prompt if not retrieved_text else f"RETRIEVED GUIDELINES:\n{retrieved_text}\n\n{prompt}"
            return self.generate(text)

        return recursive_refine(records, _generate)


def build_lora_config():
    """peft LoraConfig matching Section 3.7.7. Imported only when training."""
    from peft import LoraConfig, TaskType

    config = LoRAConfig()
    return LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


__all__ = [
    "LoRAConfig",
    "ModVoxel",
    "build_lora_config",
    "cosine_topk",
    "g",
    "prompt_from_detections",
]
