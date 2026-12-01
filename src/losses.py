"""Composite YOLO-Attention loss: BCE + CE + CIoU + Dice, Equation (14)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import LAMBDA_BOX, LAMBDA_CLS, LAMBDA_DICE, LAMBDA_OBJ


def ciou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Complete IoU on xyxy boxes. Returns the mean of (1 - CIoU)."""
    pred_x1, pred_y1, pred_x2, pred_y2 = pred.unbind(-1)
    tgt_x1, tgt_y1, tgt_x2, tgt_y2 = target.unbind(-1)
    inter_w = (torch.minimum(pred_x2, tgt_x2) - torch.maximum(pred_x1, tgt_x1)).clamp(min=0)
    inter_h = (torch.minimum(pred_y2, tgt_y2) - torch.maximum(pred_y1, tgt_y1)).clamp(min=0)
    inter = inter_w * inter_h
    pred_w = (pred_x2 - pred_x1).clamp(min=0)
    pred_h = (pred_y2 - pred_y1).clamp(min=0)
    tgt_w = (tgt_x2 - tgt_x1).clamp(min=0)
    tgt_h = (tgt_y2 - tgt_y1).clamp(min=0)
    union = pred_w * pred_h + tgt_w * tgt_h - inter + eps
    iou = inter / union
    enclose_w = torch.maximum(pred_x2, tgt_x2) - torch.minimum(pred_x1, tgt_x1)
    enclose_h = torch.maximum(pred_y2, tgt_y2) - torch.minimum(pred_y1, tgt_y1)
    center_dist = ((pred_x1 + pred_x2 - tgt_x1 - tgt_x2) ** 2 + (pred_y1 + pred_y2 - tgt_y1 - tgt_y2) ** 2) / 4
    diagonal = enclose_w ** 2 + enclose_h ** 2 + eps
    v = (4 / (math.pi ** 2)) * (torch.atan(tgt_w / (tgt_h + eps)) - torch.atan(pred_w / (pred_h + eps))) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    ciou = iou - (center_dist / diagonal + v * alpha)
    return (1 - ciou).mean()


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum(dim=(1, 2, 3))
    denominator = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * intersection + eps) / (denominator + eps)).mean()


def _decode_xyxy(box_logits: torch.Tensor, stride: int) -> torch.Tensor:
    """Map per-cell box logits to pixel xyxy. box_logits is [B, 4, H, W] as tx, ty, tw, th."""
    _, _, height, width = box_logits.shape
    device = box_logits.device
    gy, gx = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    tx, ty, tw, th = box_logits.unbind(1)
    center_x = (gx[None] + torch.sigmoid(tx)) * stride
    center_y = (gy[None] + torch.sigmoid(ty)) * stride
    box_w = torch.exp(tw.clamp(max=8)) * stride
    box_h = torch.exp(th.clamp(max=8)) * stride
    x1 = center_x - box_w / 2
    y1 = center_y - box_h / 2
    x2 = center_x + box_w / 2
    y2 = center_y + box_h / 2
    return torch.stack((x1, y1, x2, y2), dim=-1)


def composite_loss(outputs: dict, targets: dict) -> dict[str, torch.Tensor]:
    """Equation (14): λobj BCE + λcls CE + λbox CIoU + λdice Dice.

    BCE and CE read the multi-task head. CIoU reads PANet box outputs.
    Dice reads the full-resolution mask produced from the fused neck.
    """
    device = outputs["mask"].device
    obj_losses = []
    cls_losses = []
    box_losses = []
    batch = outputs["mask"].shape[0]

    for head in outputs["heads"]:
        obj_logits = head["obj"]
        cls_logits = head["cls"]
        boxes = head["boxes"]
        stride = head["stride"]
        obj_target = torch.zeros(obj_logits.shape, device=obj_logits.device, dtype=obj_logits.dtype)
        cls_terms = []
        matched_pred = []
        matched_tgt = []
        _, _, height, width = obj_logits.shape
        for index in range(batch):
            item_boxes = targets["boxes"][index]
            item_labels = targets["labels"][index]
            if item_boxes.numel() == 0:
                continue
            for box, label in zip(item_boxes, item_labels):
                center_x = ((box[0] + box[2]) / 2) / stride
                center_y = ((box[1] + box[3]) / 2) / stride
                grid_x = int(center_x.item())
                grid_y = int(center_y.item())
                if not (0 <= grid_x < width and 0 <= grid_y < height):
                    continue
                obj_target[index, 0, grid_y, grid_x] = 1.0
                cls_terms.append((cls_logits[index, :, grid_y, grid_x], label.long().to(device)))
                matched_pred.append(boxes[index, grid_y, grid_x])
                matched_tgt.append(box.to(device))
        obj_losses.append(F.binary_cross_entropy_with_logits(obj_logits, obj_target))
        if cls_terms:
            logits = torch.stack([item[0] for item in cls_terms])
            labels = torch.stack([item[1] for item in cls_terms])
            cls_losses.append(F.cross_entropy(logits, labels))
        if matched_pred:
            box_losses.append(ciou_loss(torch.stack(matched_pred), torch.stack(matched_tgt)))

    zero = outputs["mask"].sum() * 0
    obj = torch.stack(obj_losses).mean() if obj_losses else zero
    cls = torch.stack(cls_losses).mean() if cls_losses else zero
    box = torch.stack(box_losses).mean() if box_losses else zero
    dice = dice_loss(outputs["mask"], targets["masks"])
    total = LAMBDA_OBJ * obj + LAMBDA_CLS * cls + LAMBDA_BOX * box + LAMBDA_DICE * dice
    return {"loss": total, "bce": obj, "ce": cls, "ciou": box, "dice": dice}
