"""Metrics utilities for SR and detection evaluation."""
from typing import Dict, Iterable, List, Tuple

import math
import torch


def psnr(sr: torch.Tensor, hr: torch.Tensor, eps: float = 1.0e-8) -> float:
    mse = torch.mean((sr - hr) ** 2).item()
    if mse <= 0.0:
        return 100.0
    return 20.0 * math.log10(1.0 / math.sqrt(mse + eps))


def ssim(sr: torch.Tensor, hr: torch.Tensor, c1: float = 0.01 ** 2, c2: float = 0.03 ** 2) -> float:
    mu_x = sr.mean().item()
    mu_y = hr.mean().item()
    sigma_x = sr.var(unbiased=False).item()
    sigma_y = hr.var(unbiased=False).item()
    sigma_xy = ((sr - sr.mean()) * (hr - hr.mean())).mean().item()
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    if denominator == 0.0:
        return 0.0
    return float(numerator / denominator)


def compute_sr_metrics(sr: torch.Tensor, hr: torch.Tensor, metrics: Iterable[str]) -> Dict[str, float]:
    values = {}
    if "psnr" in metrics:
        values["psnr"] = psnr(sr, hr)
    if "ssim" in metrics:
        values["ssim"] = ssim(sr, hr)
    return values


def compute_detection_metrics(preds: List[Dict[str, torch.Tensor]], targets: List[Dict[str, torch.Tensor]], image_sizes: List[Tuple[int, int]], metrics: Iterable[str]) -> Dict[str, float]:
    metrics = list(metrics)
    results = {}
    if not metrics:
        return results
    aps = {}
    if "map_50" in metrics:
        aps[0.5] = _average_precision(preds, targets, image_sizes, 0.5)
        results["map_50"] = aps[0.5]
    if "map_50_95" in metrics:
        thresholds = [round(x, 2) for x in [0.5 + 0.05 * i for i in range(10)]]
        ap_vals = [aps.get(t) or _average_precision(preds, targets, image_sizes, t) for t in thresholds]
        results["map_50_95"] = float(sum(ap_vals) / len(ap_vals)) if ap_vals else 0.0
    return results


def _average_precision(preds: List[Dict[str, torch.Tensor]], targets: List[Dict[str, torch.Tensor]], image_sizes: List[Tuple[int, int]], iou_threshold: float) -> float:
    scored = []
    total_gt = 0
    for pred, target, (w, h) in zip(preds, targets, image_sizes):
        gt_boxes = target.get("boxes")
        if gt_boxes is not None:
            total_gt += int(gt_boxes.shape[0])
        p_boxes, p_scores = _normalize_preds(pred, w, h)
        if p_boxes.numel() == 0:
            continue
        for box, score in zip(p_boxes, p_scores):
            scored.append((box, score, gt_boxes))

    if total_gt == 0:
        return 0.0
    scored.sort(key=lambda x: float(x[1]), reverse=True)

    tp = []
    fp = []
    matched = 0
    for box, score, gt_boxes in scored:
        if gt_boxes is None or gt_boxes.numel() == 0:
            fp.append(1)
            tp.append(0)
            continue
        ious = _iou_with_targets(box, gt_boxes)
        max_iou = float(ious.max()) if ious.numel() else 0.0
        if max_iou >= iou_threshold:
            tp.append(1)
            fp.append(0)
            matched += 1
        else:
            tp.append(0)
            fp.append(1)

    tp_cum = torch.cumsum(torch.tensor(tp, dtype=torch.float32), dim=0)
    fp_cum = torch.cumsum(torch.tensor(fp, dtype=torch.float32), dim=0)
    recalls = tp_cum / max(total_gt, 1)
    precisions = tp_cum / torch.clamp(tp_cum + fp_cum, min=1.0)

    # Integrate precision-recall curve using trapezoidal rule
    ap = 0.0
    prev_recall = 0.0
    for precision, recall in zip(precisions.tolist(), recalls.tolist()):
        ap += precision * max(recall - prev_recall, 0.0)
        prev_recall = recall
    return float(ap)


def _normalize_preds(pred: Dict[str, torch.Tensor], width: int, height: int) -> Tuple[torch.Tensor, torch.Tensor]:
    boxes = pred.get("boxes")
    scores = pred.get("scores")
    if boxes is None or len(boxes) == 0:
        return torch.zeros((0, 4)), torch.zeros((0,))
    if isinstance(boxes, list):
        boxes = torch.stack([b if torch.is_tensor(b) else torch.tensor(b) for b in boxes], dim=0)
    if not torch.is_tensor(scores):
        scores = torch.tensor(scores, dtype=torch.float32)

    if boxes.max() <= 1.0:
        # Assume normalized cx,cy,w,h
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - w / 2.0) * width
        y1 = (cy - h / 2.0) * height
        x2 = (cx + w / 2.0) * width
        y2 = (cy + h / 2.0) * height
        boxes = torch.stack([x1, y1, x2, y2], dim=1)
    return boxes, scores


def _iou_with_targets(box: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    x1 = torch.max(box[0], gt_boxes[:, 0])
    y1 = torch.max(box[1], gt_boxes[:, 1])
    x2 = torch.min(box[2], gt_boxes[:, 2])
    y2 = torch.min(box[3], gt_boxes[:, 3])
    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union = area1 + area2 - inter
    return inter / torch.clamp(union, min=1.0e-8)
