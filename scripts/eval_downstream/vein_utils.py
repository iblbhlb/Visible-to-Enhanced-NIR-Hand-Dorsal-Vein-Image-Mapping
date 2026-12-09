"""Vein saliency and matching utilities for downstream proxy evaluation."""
import os
import re

import cv2
import numpy as np
from PIL import Image


def read_rgb_image(path):
    """Load image as RGB uint8 numpy array."""
    return np.array(Image.open(path).convert('RGB'))


def read_bgr_image(path):
    """Load image as BGR uint8 numpy array."""
    return cv2.cvtColor(read_rgb_image(path), cv2.COLOR_RGB2BGR)


def split_aligned_ab(path):
    """Split a pix2pix aligned AB image into RGB and NIR halves."""
    img = Image.open(path).convert('RGB')
    w, h = img.size
    w2 = w // 2
    rgb = np.array(img.crop((0, 0, w2, h)))
    nir = np.array(img.crop((w2, 0, w, h)))
    return rgb, nir


def subject_id_from_name(name, id_regex=None):
    """Extract subject id used for 1:N matching."""
    stem = os.path.splitext(os.path.basename(name))[0]
    if id_regex:
        match = re.search(id_regex, stem)
        if match:
            return match.group(1) if match.lastindex else match.group(0)
    for sep in ('_', '-', '.'):
        if sep in stem:
            return stem.split(sep)[0]
    return stem


def compute_vein_saliency(gray, num_orientations=8, num_scales=3):
    """Multi-scale Gabor min-fusion vein saliency map in [0, 1]."""
    gray = gray.astype(np.float32)
    if gray.max() > 1.0:
        gray /= 255.0

    h, w = gray.shape
    responses = []
    for scale_idx in range(num_scales):
        sigma = 2.5 + scale_idx * 1.5
        lambd = 8.0 + scale_idx * 2.0
        ksize = int(6 * round(sigma)) | 1
        ksize = max(ksize, 7)
        for orient_idx in range(num_orientations):
            theta = orient_idx * np.pi / num_orientations
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
            responses.append(np.abs(filtered))

    fused = np.min(np.stack(responses, axis=0), axis=0)
    fused = fused - fused.min()
    denom = fused.max() + 1e-8
    saliency = 1.0 - fused / denom
    return saliency.astype(np.float32)


def binarize_saliency(saliency):
    """Otsu binarization for vein region mask."""
    sal_u8 = np.clip(saliency * 255.0, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (mask > 0).astype(np.uint8)


def resize_to_match(img, target_shape):
    """Resize HW or HWC image to target (H, W)."""
    target_h, target_w = target_shape
    if img.ndim == 2:
        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def saliency_metrics(pred_rgb, ref_rgb):
    """Compare predicted-image saliency against NIR-reference saliency."""
    if pred_rgb.shape[:2] != ref_rgb.shape[:2]:
        ref_rgb = resize_to_match(ref_rgb, pred_rgb.shape[:2])
    pred_gray = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY)
    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)

    pred_sal = compute_vein_saliency(pred_gray)
    ref_sal = compute_vein_saliency(ref_gray)

    pred_mask = binarize_saliency(pred_sal)
    ref_mask = binarize_saliency(ref_sal)

    intersection = np.logical_and(pred_mask, ref_mask).sum()
    union = np.logical_or(pred_mask, ref_mask).sum()
    pred_sum = pred_mask.sum()
    ref_sum = ref_mask.sum()

    iou = intersection / (union + 1e-8)
    dice = 2.0 * intersection / (pred_sum + ref_sum + 1e-8)
    precision = intersection / (pred_sum + 1e-8)
    recall = intersection / (ref_sum + 1e-8)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)

    # vein contrast index: std of saliency relative to mean intensity
    vci_pred = float(pred_sal.std() / (pred_gray.mean() / 255.0 + 1e-8))
    vci_ref = float(ref_sal.std() / (ref_gray.mean() / 255.0 + 1e-8))

    return {
        'f1': float(f1),
        'iou': float(iou),
        'dice': float(dice),
        'precision': float(precision),
        'recall': float(recall),
        'vci': float(vci_pred),
        'vci_ref': float(vci_ref),
        'pred_saliency': pred_sal,
        'ref_saliency': ref_sal,
        'pred_mask': pred_mask,
        'ref_mask': ref_mask,
    }


def extract_vein_feature(rgb_img):
    """Handcrafted vein feature for 1:N gallery matching."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    saliency = compute_vein_saliency(gray)
    sal_u8 = np.clip(saliency * 255.0, 0, 255).astype(np.uint8)

    hist_sal = cv2.calcHist([sal_u8], [0], None, [32], [0, 256]).flatten()
    hist_gray = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()

    energies = []
    for orient_idx in range(8):
        theta = orient_idx * np.pi / 8.0
        kernel = cv2.getGaborKernel((21, 21), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
        energies.append(np.mean(np.abs(filtered)))

    feat = np.concatenate([
        hist_sal,
        hist_gray,
        np.asarray(energies, dtype=np.float32),
        np.asarray([gray.mean(), gray.std(), saliency.mean(), saliency.std()], dtype=np.float32),
    ]).astype(np.float64)
    feat /= np.linalg.norm(feat) + 1e-8
    return feat


def rank_gallery(query_feat, gallery_feats):
    """Return sorted gallery indices by ascending distance."""
    distances = np.linalg.norm(gallery_feats - query_feat[None, :], axis=1)
    return np.argsort(distances)


def topk_accuracy(query_ids, gallery_ids, query_feats, gallery_feats, topk=(1, 5)):
    """1:N identification against a gallery with multiple templates per subject.

    The gallery contains the records of all subjects; only the query record
    itself is removed, so a correct top-k hit retrieves another capture of the
    same subject (chance Top-1 is num_subject_templates/num_gallery_records).
    """
    hits = {k: 0 for k in topk}
    total = len(query_ids)
    if total == 0:
        return {f'top{k}': 0.0 for k in topk}

    for idx, query_id in enumerate(query_ids):
        mask = np.arange(len(gallery_ids)) != idx
        g_ids = [gallery_ids[i] for i in range(len(gallery_ids)) if mask[i]]
        g_feats = gallery_feats[mask]
        order = rank_gallery(query_feats[idx], g_feats)
        for k in topk:
            k_eff = min(k, len(order))
            top_ids = [g_ids[i] for i in order[:k_eff]]
            if query_id in top_ids:
                hits[k] += 1

    return {f'top{k}': 100.0 * hits[k] / total for k in topk}


def aggregate_metrics(per_image_metrics):
    """Mean/std over per-image metric dicts."""
    if not per_image_metrics:
        return {}
    keys = per_image_metrics[0].keys()
    summary = {}
    for key in keys:
        values = np.asarray([m[key] for m in per_image_metrics], dtype=np.float64)
        summary[f'{key}_mean'] = float(values.mean())
        summary[f'{key}_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return summary
