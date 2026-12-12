"""Grad-CAM attribution and localization / overlap helpers for 3-class brain MRI classifiers.

Supports the architectures in brainmri/models.py (resnet18, resnet50, efficientnet_b0).
Shared by scripts/gradcam.py and scripts/compare_gradcam_cf.py so model loading,
Grad-CAM computation, top-k thresholding, and overlap metrics stay identical.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from .data import IMAGENET_MEAN, IMAGENET_STD
from .models import build_model


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Load a trained classifier checkpoint onto `device` in eval mode with frozen parameters."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"], pretrained=False).to(device).eval()
    model.load_state_dict(ck["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def target_layer_for(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final convolutional block used for Grad-CAM."""
    if model_name in ("resnet18", "resnet50"):
        return model.layer4[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported model architecture for Grad-CAM: '{model_name}'")


def preprocess_uint8_batch(images_u8: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    """Convert (B, H, W) uint8 grayscale slices to (B, 3, img_size, img_size) ImageNet-normalised tensors."""
    x = torch.from_numpy(np.asarray(images_u8)).to(device=device, dtype=torch.float32).div_(255.0)
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.shape[-2:] != (img_size, img_size):
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", antialias=True, align_corners=False)
    x = x.clamp(0.0, 1.0).expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def compute_gradcam_batch(
    model: nn.Module,
    target_layer: nn.Module,
    x: torch.Tensor,
    out_size: int,
    target_classes: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalised Grad-CAM heatmaps (B, out_size, out_size) and class probs (B, C).

    If `target_classes` is None, differentiates the predicted (argmax) class logit per sample.
    Input `x` does not need requires_grad set by the caller; gradients are tracked wrt `x` so
    parameter gradients never need to be allocated.
    """
    captured: list[torch.Tensor] = []

    def _forward_hook(_module, _inp, output):
        captured.append(output)

    handle = target_layer.register_forward_hook(_forward_hook)
    try:
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            logits = model(x_in)
            if not captured:
                raise RuntimeError("Grad-CAM forward hook did not capture activations.")
            acts = captured[0]
            probs = torch.softmax(logits.detach().float(), dim=1)
            if target_classes is None:
                cls_idx = logits.detach().argmax(dim=1)
            else:
                cls_idx = target_classes.to(logits.device, dtype=torch.long)
            scores = logits.gather(1, cls_idx.view(-1, 1)).sum()
            grads = torch.autograd.grad(scores, acts, retain_graph=False)[0]
    finally:
        handle.remove()

    # Global-average-pool gradients over spatial dims, combine with activations, ReLU, upsample.
    weights = grads.detach().float().mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts.detach().float()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(out_size, out_size), mode="bilinear", align_corners=False)[:, 0]

    flat_max = cam.flatten(1).amax(dim=1).view(-1, 1, 1)
    cam = torch.where(flat_max > 1e-8, cam / flat_max.clamp_min(1e-8), torch.zeros_like(cam))
    return cam.cpu().numpy().astype(np.float32), probs.cpu().numpy().astype(np.float32)


def dilate_binary_mask(mask: np.ndarray, dilate_px: int) -> np.ndarray:
    """Return boolean mask optionally dilated by `dilate_px` iterations (8-connected)."""
    m = np.asarray(mask) > 0
    if dilate_px > 0:
        m = ndimage.binary_dilation(m, iterations=dilate_px)
    return m


def mask_energy_share(score_map: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of total non-negative attribution mass falling inside `mask`."""
    m = np.asarray(mask) > 0
    vals = np.maximum(np.asarray(score_map, dtype=np.float64), 0.0)
    total = float(vals.sum())
    if total <= 1e-12 or not m.any():
        return 0.0
    return float(vals[m].sum() / total)


def pointing_game_hit(cam: np.ndarray, mask: np.ndarray) -> int:
    """1 if the peak Grad-CAM pixel falls inside `mask`, else 0."""
    m = np.asarray(mask) > 0
    arr = np.asarray(cam, dtype=np.float32)
    if arr.max() <= 1e-12 or not m.any():
        return 0
    y, x = np.unravel_index(int(np.argmax(arr)), arr.shape)
    return int(bool(m[y, x]))


def top_fraction_mask(score_map: np.ndarray, top_frac: float = 0.10) -> np.ndarray:
    """Select the top `top_frac` pixels among positive entries (handles sparse zero-heavy maps safely).

    In mask-constrained counterfactuals, >90% of pixels may be exactly 0. A naive quantile >= 0.0
    would select the whole background; restricting candidates to positive entries avoids that failure.
    """
    if not (0.0 < top_frac <= 1.0):
        raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
    arr = np.asarray(score_map, dtype=np.float32)
    flat = arr.ravel()
    pos_idx = np.flatnonzero(flat > 1e-8)
    out = np.zeros(flat.size, dtype=bool)
    if pos_idx.size == 0:
        return out.reshape(arr.shape)
    k = max(1, int(round(top_frac * flat.size)))
    if pos_idx.size <= k:
        out[pos_idx] = True
    else:
        top_local = np.argpartition(flat[pos_idx], -k)[-k:]
        out[pos_idx[top_local]] = True
    return out.reshape(arr.shape)


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-Union between two boolean masks."""
    ab = np.asarray(a, dtype=bool)
    bb = np.asarray(b, dtype=bool)
    union = int(np.logical_or(ab, bb).sum())
    if union == 0:
        return 0.0
    inter = int(np.logical_and(ab, bb).sum())
    return float(inter / union)
