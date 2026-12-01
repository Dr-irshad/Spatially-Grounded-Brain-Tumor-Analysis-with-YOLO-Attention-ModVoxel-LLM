"""Training loop locked to Section 3.7.2.

The loop does not fabricate metrics. It trains only when a real dataloader is passed.
"""

from __future__ import annotations

import argparse

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import (
    BATCH_SIZE_PER_GPU,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    EVAL_BATCH_SIZE,
    GLOBAL_BATCH_SIZE,
    GPU_COUNT,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    WEIGHT_DECAY,
)
from .losses import composite_loss


class EarlyStopping:
    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE):
        self.patience = patience
        self.best = float("inf")
        self.waits = 0

    def step(self, value: float) -> bool:
        if value < self.best:
            self.best = value
            self.waits = 0
            return False
        self.waits += 1
        return self.waits >= self.patience


def build_optimizer(model: torch.nn.Module) -> AdamW:
    return AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def build_scheduler(optimizer: AdamW) -> CosineAnnealingLR:
    return CosineAnnealingLR(optimizer, T_max=EPOCHS)


def assert_batch_geometry() -> None:
    if BATCH_SIZE_PER_GPU * GPU_COUNT != GLOBAL_BATCH_SIZE:
        raise RuntimeError("per-GPU batch size × 4 GPUs must equal the global batch of 64")
    if EVAL_BATCH_SIZE != 1:
        raise RuntimeError("latency evaluation uses batch size 1")


def train_one_epoch(model, loader, optimizer, device: str) -> float:
    model.train()
    total = 0.0
    steps = 0
    for batch in loader:
        images = batch["image"].to(device)
        targets = {
            "boxes": [boxes.to(device) for boxes in batch["boxes"]],
            "labels": [labels.to(device) for labels in batch["labels"]],
            "masks": batch["masks"].to(device),
        }
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        losses = composite_loss(outputs, targets)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()
        total += float(losses["loss"].detach())
        steps += 1
    return total / max(steps, 1)


def fit(model, loader, device: str | None = None, epochs: int = EPOCHS) -> dict:
    assert_batch_geometry()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)
    stopper = EarlyStopping()
    history = []
    for epoch in range(epochs):
        loss = train_one_epoch(model, loader, optimizer, device)
        scheduler.step()
        history.append({"epoch": epoch, "loss": loss, "lr": optimizer.param_groups[0]["lr"]})
        if stopper.step(loss):
            break
    return {"epochs_completed": len(history), "history": history, "best_loss": stopper.best}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO-Attention with the Section 3.7 schedule.")
    parser.add_argument("--data", required=True, help="Dataset root. This reference entry point does not download data.")
    args = parser.parse_args()
    raise SystemExit(
        "A dataloader for the local dataset has not been attached. "
        f"Requested data root: {args.data}. "
        "Pass a dataloader to src.train.fit(). "
        "The locked schedule is 100 epochs, AdamW (lr=1e-3, weight_decay=5e-4), "
        "cosine annealing, patience 10, and batch size 16 per GPU."
    )


if __name__ == "__main__":
    main()
