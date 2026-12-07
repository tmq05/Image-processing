"""
Module tính các chỉ số đánh giá định lượng phân đoạn ảnh (Segmentation Metrics):
- IoU (Jaccard Index)
- Dice Coefficient (F1-score)
- Precision, Recall
- Leakage Rate (Tỷ lệ tràn vùng ra ngoài Ground Truth)
- Boundary F1-Score (BF1 - Độ chính xác khớp đường biên trong dung sai tol_px)
"""

from typing import Dict
import cv2
import numpy as np


def _extract_boundary(mask_bool: np.ndarray) -> np.ndarray:
    """Trích xuất đường biên 1-pixel bên trong mặt nạ nhị phân (xử lý chuẩn cả viền chạm mép ảnh)."""
    u8 = mask_bool.astype(np.uint8)
    if not np.any(u8):
        return np.zeros_like(mask_bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    eroded = cv2.erode(u8, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (u8 - eroded) > 0


def compute_boundary_f1(pred_bool: np.ndarray, gt_bool: np.ndarray, tol_px: int = 2) -> float:
    """
    Tính chỉ số Boundary F1-Score (BF1) với dung sai khoảng cách tol_px pixel.
    Đánh giá trực tiếp mức độ ôm sát ranh giới đối tượng.
    """
    b_pred = _extract_boundary(pred_bool)
    b_gt = _extract_boundary(gt_bool)

    n_pred = int(b_pred.sum())
    n_gt = int(b_gt.sum())
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    ksize = 2 * max(1, int(tol_px)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    gt_dil = cv2.dilate(b_gt.astype(np.uint8), kernel) > 0
    pred_dil = cv2.dilate(b_pred.astype(np.uint8), kernel) > 0

    b_prec = float(np.logical_and(b_pred, gt_dil).sum()) / n_pred
    b_rec = float(np.logical_and(b_gt, pred_dil).sum()) / n_gt
    if (b_prec + b_rec) == 0.0:
        return 0.0
    return (2.0 * b_prec * b_rec) / (b_prec + b_rec)


def evaluate_segmentation(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """
    So sánh mặt nạ dự đoán (pred_mask) với Ground Truth (gt_mask).

    Returns
    -------
    dict
        Các chỉ số iou, dice, precision, recall, leakage_rate, boundary_f1, area_ratio.
    """
    pred = pred_mask > 0
    gt = gt_mask > 0

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    pred_area = tp + fp
    gt_area = tp + fn
    union = tp + fp + fn

    iou = tp / union if union > 0 else 1.0
    dice = (2.0 * tp) / (pred_area + gt_area) if (pred_area + gt_area) > 0 else 1.0
    precision = tp / pred_area if pred_area > 0 else 0.0
    recall = tp / gt_area if gt_area > 0 else 0.0
    leakage_rate = fp / pred_area if pred_area > 0 else 0.0
    area_ratio = pred_area / gt_area if gt_area > 0 else 0.0
    bf1 = compute_boundary_f1(pred, gt, tol_px=2)

    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "leakage_rate": round(leakage_rate, 4),
        "boundary_f1": round(bf1, 4),
        "area_ratio": round(area_ratio, 4),
        "pred_area": pred_area,
        "gt_area": gt_area,
    }
