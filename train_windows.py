from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.windows_dataset import DatasetConfig, MuralRestorationDataset
from src.models.pytorch_architecture import ArchConfig, LightweightPatchGAN, RestorationArch

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class PerceptualLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
        laplace = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplace", laplace.view(1, 1, 3, 3))

    def _feature_pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        channels = x.shape[1]
        sobel_x = self.sobel_x.repeat(channels, 1, 1, 1)
        sobel_y = self.sobel_y.repeat(channels, 1, 1, 1)
        laplace = self.laplace.repeat(channels, 1, 1, 1)

        grad_x = F.conv2d(x, sobel_x, padding=1, groups=channels)
        grad_y = F.conv2d(x, sobel_y, padding=1, groups=channels)
        edges = torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)
        curv = F.conv2d(x, laplace, padding=1, groups=channels).abs()
        pooled_2 = F.avg_pool2d(x, kernel_size=2, stride=2)
        pooled_4 = F.avg_pool2d(x, kernel_size=4, stride=4)
        return [x, edges, curv, pooled_2, pooled_4]

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_pyramid = [
            mask,
            mask,
            mask,
            F.avg_pool2d(mask, kernel_size=2, stride=2),
            F.avg_pool2d(mask, kernel_size=4, stride=4),
        ]
        pred_feats = self._feature_pyramid(pred)
        target_feats = self._feature_pyramid(target)

        loss = pred.new_tensor(0.0)
        for pred_feat, target_feat, feat_mask in zip(pred_feats, target_feats, mask_pyramid):
            expanded_mask = feat_mask.expand(-1, pred_feat.shape[1], -1, -1)
            denom = expanded_mask.sum().clamp_min(1.0)
            loss = loss + (pred_feat - target_feat).abs().mul(expanded_mask).sum() / denom
        return loss / len(pred_feats)


class CSVMetricLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.fieldnames = [
            "epoch",
            "train_total",
            "train_hole_l1",
            "train_valid_loss",
            "train_perceptual",
            "train_ssim",
            "train_edge",
            "train_chroma",
            "train_boundary_drift",
            "train_seam_chroma_jump",
            "train_seam_luminance_jump",
            "train_seam_gradient_jump",
            "train_seam_frequency_mismatch",
            "train_branch_decorrelation",
            "train_gate_supervision",
            "train_symmetry",
            "train_adv_loss",
            "train_d_loss",
            "val_total",
            "val_hole_l1",
            "val_valid_loss",
            "val_perceptual",
            "val_ssim",
            "val_edge",
            "val_chroma",
            "val_boundary_drift",
            "val_seam_chroma_jump",
            "val_seam_luminance_jump",
            "val_seam_gradient_jump",
            "val_seam_frequency_mismatch",
            "val_branch_decorrelation",
            "val_gate_supervision",
            "val_symmetry",
        ]

    def write(self, row: Dict[str, float | int]) -> None:
        file_exists = self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Windows-native mural restoration training for RTX 5060 Ti.")
    parser.add_argument("--data-root", type=Path, default=Path("data") / "mural_dh")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--d-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--adv-weight", type=float, default=0.2)
    parser.add_argument("--d-update-interval", type=int, default=2)
    parser.add_argument("--perceptual-halo-kernel", type=int, default=9)
    parser.add_argument("--boundary-weight", type=float, default=0.2)
    parser.add_argument("--boundary-kernel", type=int, default=5)
    parser.add_argument("--hole-edge-weight", type=float, default=0.0)
    parser.add_argument("--chroma-weight", type=float, default=0.0)
    parser.add_argument("--boundary-drift-weight", type=float, default=0.0)
    parser.add_argument("--real-ignore-kernel", type=int, default=5)
    parser.add_argument("--use-soft-input-masks", action="store_true")
    parser.add_argument("--soft-mask-min-radius", type=int, default=2)
    parser.add_argument("--soft-mask-max-radius", type=int, default=10)
    parser.add_argument("--soft-mask-gradient-sensitivity", type=float, default=1.5)
    parser.add_argument("--real-morphology-synthetic-prob", type=float, default=0.0)
    parser.add_argument("--branch-dropout-prob", type=float, default=0.0)
    parser.add_argument("--branch-decorrelation-weight", type=float, default=0.0)
    parser.add_argument("--gate-supervision-weight", type=float, default=0.0)
    parser.add_argument("--ablate-chroma-loss", action="store_true")
    parser.add_argument("--ablate-boundary-drift-loss", action="store_true")
    parser.add_argument("--ablate-base-color-anchor", action="store_true")
    parser.add_argument("--ablate-privileged-dictionary", action="store_true")
    parser.add_argument("--ablate-symmetry-gate", action="store_true")
    parser.add_argument("--ablate-mask-aware-attention", action="store_true")
    parser.add_argument("--context-lr-scale", type=float, default=0.2)
    parser.add_argument("--bottleneck-lr-scale", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--preview-count", type=int, default=0)
    parser.add_argument("--resume-from", choices=("latest", "best", "none"), default="latest")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument(
        "--generator-training-mode",
        choices=("auto", "full", "compatible-finetune", "bottleneck-refresh"),
        default="auto",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dirs(args: argparse.Namespace) -> Dict[str, Path]:
    image_dir = args.image_dir or (args.data_root / "images")
    mask_dir = args.mask_dir or (args.data_root / "masks")
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    return {"image_dir": image_dir, "mask_dir": mask_dir}


def build_loaders(args: argparse.Namespace, dirs: Dict[str, Path]) -> tuple[DataLoader, DataLoader]:
    train_dataset = MuralRestorationDataset(
        dirs["image_dir"],
        dirs["mask_dir"],
        config=DatasetConfig(
            crop_size=args.crop_size,
            horizontal_flip=True,
            is_train=True,
            synthetic_seed=args.seed,
            use_synthetic_masks=True,
            real_morphology_synthetic_prob=args.real_morphology_synthetic_prob,
        ),
    )
    val_dataset = MuralRestorationDataset(
        dirs["image_dir"],
        dirs["mask_dir"],
        config=DatasetConfig(
            crop_size=args.crop_size,
            horizontal_flip=False,
            is_train=False,
            synthetic_seed=args.seed,
            use_synthetic_masks=True,
            real_morphology_synthetic_prob=0.0,
        ),
    )
    indices = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
    val_len = max(1, int(len(indices) * args.val_ratio))
    train_len = max(1, len(indices) - val_len)
    if train_len + val_len > len(indices):
        val_len = len(indices) - train_len
    train_indices = indices[:train_len]
    val_indices = indices[train_len : train_len + val_len]
    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(val_dataset, val_indices)

    common = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader


def sobel_edges(x: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    channels = x.shape[1]
    kernel_x = kernel_x.repeat(channels, 1, 1, 1)
    kernel_y = kernel_y.repeat(channels, 1, 1, 1)
    grad_x = F.conv2d(x, kernel_x, padding=1, groups=channels)
    grad_y = F.conv2d(x, kernel_y, padding=1, groups=channels)
    return torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)


def masked_ssim_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    channels = pred.shape[1]
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)
    mu_y = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)
    sigma_x = F.avg_pool2d(pred * pred, kernel_size=3, stride=1, padding=1) - mu_x.square()
    sigma_y = F.avg_pool2d(target * target, kernel_size=3, stride=1, padding=1) - mu_y.square()
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=3, stride=1, padding=1) - mu_x * mu_y

    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-6
    )
    expanded_mask = mask.expand(-1, channels, -1, -1)
    denom = expanded_mask.sum().clamp_min(1.0)
    return 1.0 - ssim_map.mul(expanded_mask).sum() / denom


def dilate_mask(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size == 1:
        return mask.clamp(0.0, 1.0)
    return F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2).clamp(0.0, 1.0)


def erode_mask(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size == 1:
        return mask.clamp(0.0, 1.0)
    return (1.0 - F.max_pool2d(1.0 - mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)).clamp(0.0, 1.0)


def build_perceptual_mask(
    eval_mask: torch.Tensor,
    real_mask: torch.Tensor,
    halo_kernel: int,
) -> torch.Tensor:
    # Expand the supervised hole slightly so perceptual features can align texture transitions
    # without leaking loss into naturally damaged regions.
    return dilate_mask(eval_mask, halo_kernel) * (1.0 - real_mask)


def build_discriminator_inputs(
    target: torch.Tensor,
    eval_mask: torch.Tensor,
    restored: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    fake_composite = target * (1.0 - eval_mask) + restored * eval_mask
    return target, fake_composite


def reconstruction_score(metrics: Dict[str, float]) -> float:
    return (
        metrics["hole_l1"]
        + (0.25 * metrics["perceptual"])
        + (0.15 * metrics["boundary"])
        + (0.1 * metrics["valid_loss"])
    )


def build_boundary_band(
    eval_mask: torch.Tensor,
    real_mask: torch.Tensor,
    boundary_kernel: int,
) -> torch.Tensor:
    outer = dilate_mask(eval_mask, boundary_kernel)
    inner = erode_mask(eval_mask, boundary_kernel)
    boundary_band = torch.clamp(outer - inner, 0.0, 1.0)
    return boundary_band * (1.0 - real_mask)


def build_inner_boundary_band(
    eval_mask: torch.Tensor,
    real_mask: torch.Tensor,
    boundary_kernel: int,
) -> torch.Tensor:
    inner = erode_mask(eval_mask, boundary_kernel)
    inner_band = torch.clamp(eval_mask - inner, 0.0, 1.0)
    return inner_band * (1.0 - real_mask)


def rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]
    y = (0.299 * r) + (0.587 * g) + (0.114 * b)
    cb = (-0.168736 * r) - (0.331264 * g) + (0.5 * b) + 0.5
    cr = (0.5 * r) - (0.418688 * g) - (0.081312 * b) + 0.5
    return torch.cat([y, cb, cr], dim=1)


def masked_scalar_mean(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.shape[1] == 1 and tensor.shape[1] != 1:
        mask = mask.expand(-1, tensor.shape[1], -1, -1)
    return tensor.mul(mask).sum() / mask.sum().clamp_min(1.0)


def local_frequency_energy(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    low = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    return (x - low).abs()


def compute_seam_metrics(
    target: torch.Tensor,
    restored: torch.Tensor,
    eval_mask: torch.Tensor,
    real_mask: torch.Tensor,
    boundary_kernel: int,
) -> Dict[str, torch.Tensor]:
    outer_band = torch.clamp(dilate_mask(eval_mask, boundary_kernel) - eval_mask, 0.0, 1.0) * (1.0 - real_mask)
    inner_band = build_inner_boundary_band(eval_mask, real_mask, boundary_kernel)
    restored_ycbcr = rgb_to_ycbcr(restored)
    target_ycbcr = rgb_to_ycbcr(target)
    restored_edges = sobel_edges(restored)
    target_edges = sobel_edges(target)
    restored_frequency = local_frequency_energy(restored)
    target_frequency = local_frequency_energy(target)

    inner_y = masked_scalar_mean(restored_ycbcr[:, 0:1], inner_band)
    outer_y = masked_scalar_mean(target_ycbcr[:, 0:1], outer_band)
    inner_chroma = masked_scalar_mean(restored_ycbcr[:, 1:], inner_band)
    outer_chroma = masked_scalar_mean(target_ycbcr[:, 1:], outer_band)
    inner_grad = masked_scalar_mean(restored_edges, inner_band)
    outer_grad = masked_scalar_mean(target_edges, outer_band)
    inner_freq = masked_scalar_mean(restored_frequency, inner_band)
    outer_freq = masked_scalar_mean(target_frequency, outer_band)
    return {
        "seam_chroma_jump": (inner_chroma - outer_chroma).abs().detach(),
        "seam_luminance_jump": (inner_y - outer_y).abs().detach(),
        "seam_gradient_jump": (inner_grad - outer_grad).abs().detach(),
        "seam_frequency_mismatch": (inner_freq - outer_freq).abs().detach(),
    }


def build_soft_context_mask(
    image: torch.Tensor,
    hard_mask: torch.Tensor,
    min_radius: int,
    max_radius: int,
    gradient_sensitivity: float,
) -> torch.Tensor:
    hard_mask = hard_mask.float().clamp(0.0, 1.0)
    max_radius = max(0, int(max_radius))
    if max_radius <= 0 or not bool(hard_mask.any()):
        return hard_mask

    min_radius = max(0, min(int(min_radius), max_radius))
    previous = hard_mask
    distance = torch.zeros_like(hard_mask)
    support = torch.zeros_like(hard_mask)
    for radius in range(1, max_radius + 1):
        dilated = dilate_mask(hard_mask, (radius * 2) + 1)
        ring = torch.clamp(dilated - previous, 0.0, 1.0)
        distance = distance + (ring * float(radius))
        support = torch.maximum(support, ring)
        previous = dilated

    denom = float(max(max_radius - min_radius, 1))
    radial = 1.0 - ((distance - float(min_radius)).clamp_min(0.0) / denom)
    radial = radial.clamp(0.0, 1.0) * support

    if gradient_sensitivity > 0.0:
        gray = image.float().mean(dim=1, keepdim=True)
        gradient = sobel_edges(gray)
        pooled_gradient = F.avg_pool2d(gradient, kernel_size=5, stride=1, padding=2)
        per_sample_scale = pooled_gradient.flatten(1).mean(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
        normalized_gradient = (pooled_gradient / per_sample_scale).clamp(0.0, 4.0)
        gradient_gate = torch.exp(-float(gradient_sensitivity) * normalized_gradient)
    else:
        gradient_gate = torch.ones_like(hard_mask)

    # The outside ring is only a context taper. Hard-mask pixels stay exactly 1.0,
    # which guarantees damaged RGB is never visible to the model.
    outside_soft = 0.35 * radial * gradient_gate
    soft_mask = torch.maximum(hard_mask, outside_soft)
    return soft_mask.clamp(0.0, 1.0)


def compute_real_preservation_loss(
    target: torch.Tensor,
    real_mask: torch.Tensor,
    outputs: Dict[str, torch.Tensor],
    real_ignore_kernel: int,
) -> Dict[str, torch.Tensor]:
    restored = outputs["restored"]
    clean_mask = 1.0 - dilate_mask(real_mask, real_ignore_kernel)
    clean_mean = clean_mask.mean().clamp_min(1e-8)
    valid_l1 = (restored - target).abs().mul(clean_mask).mean() / clean_mean
    return {
        "valid_l1": valid_l1,
        "clean_mask_mean": clean_mask.mean().detach(),
    }


def compute_supervised_loss(
    target: torch.Tensor,
    real_mask: torch.Tensor,
    eval_mask: torch.Tensor,
    outputs: Dict[str, torch.Tensor],
    perceptual_loss: PerceptualLoss,
    adv_weight: float,
    perceptual_halo_kernel: int,
    boundary_weight: float,
    boundary_kernel: int,
    hole_edge_weight: float,
    chroma_weight: float,
    boundary_drift_weight: float,
    real_ignore_kernel: int,
    branch_decorrelation_weight: float,
    gate_supervision_weight: float,
    real_valid_l1: torch.Tensor | None = None,
    adv_loss: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    restored = outputs["restored"]
    real_ignore_band = dilate_mask(real_mask, real_ignore_kernel)
    clean_mask = 1.0 - torch.clamp(eval_mask + real_ignore_band, 0.0, 1.0)
    eval_mean = eval_mask.mean().clamp_min(1e-8)
    clean_mean = clean_mask.mean().clamp_min(1e-8)
    perceptual_mask = build_perceptual_mask(eval_mask, real_mask, perceptual_halo_kernel)
    boundary_band = build_boundary_band(eval_mask, real_mask, boundary_kernel)
    inner_boundary_band = build_inner_boundary_band(eval_mask, real_mask, boundary_kernel)
    boundary_mean = boundary_band.mean().clamp_min(1e-8)
    inner_boundary_mean = inner_boundary_band.mean().clamp_min(1e-8)

    hole_l1 = (restored - target).abs().mul(eval_mask).mean() / eval_mean
    valid_l1 = (restored - target).abs().mul(clean_mask).mean() / clean_mean
    perceptual = perceptual_loss(restored, target, perceptual_mask)
    restored_edges = sobel_edges(restored)
    target_edges = sobel_edges(target)
    hole_ssim = masked_ssim_loss(restored, target, eval_mask)
    edge_diff = (restored_edges - target_edges).abs()
    # Focus gradient supervision on the synthetic inpainting region so the decoder
    # is pushed to rebuild scratches and contours instead of washing them out.
    hole_edge = edge_diff.mul(eval_mask).mean() / eval_mean
    restored_ycbcr = rgb_to_ycbcr(restored)  # shape: (B, 3, H, W)
    target_ycbcr = rgb_to_ycbcr(target)  # shape: (B, 3, H, W)
    anchor_ycbcr = rgb_to_ycbcr(outputs["base_color_anchor"])  # shape: (B, 3, H, W)
    chroma_diff = (restored_ycbcr[:, 1:] - target_ycbcr[:, 1:]).abs()  # shape: (B, 2, H, W)
    chroma_loss = chroma_diff.mul(eval_mask).mean() / eval_mean
    boundary_drift = (restored_ycbcr[:, 1:] - anchor_ycbcr[:, 1:]).abs().mul(inner_boundary_band).mean() / inner_boundary_mean
    boundary_l1 = (restored - target).abs().mul(boundary_band).mean() / boundary_mean
    boundary_grad = edge_diff.mul(boundary_band).mean() / boundary_mean
    boundary_loss = boundary_l1 + (0.5 * boundary_grad)
    seam_metrics = compute_seam_metrics(
        target=target,
        restored=restored,
        eval_mask=eval_mask,
        real_mask=real_mask,
        boundary_kernel=boundary_kernel,
    )
    bottleneck_eval_mask = F.interpolate(
        eval_mask,
        size=outputs["prior_delta"].shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)
    bottleneck_eval_sum = bottleneck_eval_mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    prior_delta = outputs["prior_delta"]
    mirrored_delta = outputs["mirrored_delta"]
    prior_center = (prior_delta.mul(bottleneck_eval_mask).sum(dim=(2, 3), keepdim=True) / bottleneck_eval_sum).detach()
    mirror_center = (mirrored_delta.mul(bottleneck_eval_mask).sum(dim=(2, 3), keepdim=True) / bottleneck_eval_sum).detach()
    prior_centered = (prior_delta - prior_center) * bottleneck_eval_mask
    mirror_centered = (mirrored_delta - mirror_center) * bottleneck_eval_mask
    prior_vec = prior_centered.flatten(1)
    mirror_vec = mirror_centered.flatten(1)
    feature_active = bottleneck_eval_mask.flatten(1).sum(dim=1) > 0.0
    if bool(feature_active.any()):
        prior_active = prior_vec[feature_active]
        mirror_active = mirror_vec[feature_active]
        branch_decorrelation = torch.nn.functional.cosine_similarity(
            prior_active,
            mirror_active,
            dim=1,
            eps=1e-6,
        ).abs().mean()
    else:
        branch_decorrelation = restored.new_tensor(0.0)

    gate_supervision = restored.new_tensor(0.0)
    if gate_supervision_weight > 0.0 and "ablation_local_prior" in outputs and "ablation_local_mirrored" in outputs:
        prior_error_map = (outputs["ablation_local_prior"] - target).abs().mean(dim=1, keepdim=True)  # shape: (B, 1, H, W)
        mirror_error_map = (outputs["ablation_local_mirrored"] - target).abs().mean(dim=1, keepdim=True)  # shape: (B, 1, H, W)
        preference_delta = ((prior_error_map - mirror_error_map) / (prior_error_map + mirror_error_map + 1e-6)).clamp(-1.0, 1.0)  # shape: (B, 1, H, W)
        mirror_target = (0.5 + (0.5 * preference_delta)).detach()  # shape: (B, 1, H, W)
        mirror_confidence = preference_delta.abs().detach()  # shape: (B, 1, H, W)
        gate_size = outputs["symmetry_gate"].shape[-2:]
        gate_mask = F.interpolate(eval_mask, size=gate_size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)  # shape: (B, 1, H/8, W/8)
        gate_target_num = F.interpolate(mirror_target * eval_mask, size=gate_size, mode="bilinear", align_corners=False)  # shape: (B, 1, H/8, W/8)
        gate_conf_num = F.interpolate(mirror_confidence * eval_mask, size=gate_size, mode="bilinear", align_corners=False)  # shape: (B, 1, H/8, W/8)
        gate_target = (gate_target_num / gate_mask.clamp_min(1e-6)).clamp(0.0, 1.0)  # shape: (B, 1, H/8, W/8)
        gate_confidence = (gate_conf_num / gate_mask.clamp_min(1e-6)).clamp(0.0, 1.0)  # shape: (B, 1, H/8, W/8)
        gate_weight = gate_mask * gate_confidence  # shape: (B, 1, H/8, W/8)
        gate_prediction = outputs["symmetry_gate"].float().clamp(1e-4, 1.0 - 1e-4)  # shape: (B, 1, H/8, W/8)
        gate_target = gate_target.float()  # shape: (B, 1, H/8, W/8)
        gate_bce = -(
            gate_target * gate_prediction.log()
            + (1.0 - gate_target) * torch.log1p(-gate_prediction)
        )  # shape: (B, 1, H/8, W/8)
        gate_supervision = gate_bce.mul(gate_weight).sum() / gate_weight.sum().clamp_min(1.0)

    overlap = (1.0 - real_mask) * (1.0 - torch.flip(real_mask, dims=[3]))
    gate_weight = F.interpolate(
        outputs["symmetry_gate"].detach(),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    symmetry_weight = overlap * gate_weight
    flipped_restored = torch.flip(restored, dims=[3])
    symmetry = (restored - flipped_restored).abs().mul(symmetry_weight).sum() / symmetry_weight.sum().clamp_min(1.0)

    if real_valid_l1 is None:
        valid_loss = valid_l1
        real_valid_metric = valid_l1
    else:
        valid_loss = 0.5 * valid_l1 + 0.5 * real_valid_l1
        real_valid_metric = real_valid_l1
    adv_term = adv_loss if adv_loss is not None else restored.new_tensor(0.0)
    total = (
        (0.5 * hole_l1)
        + (0.5 * valid_loss)
        + (1.0 * perceptual)
        + (boundary_weight * boundary_loss)
        + (hole_edge_weight * hole_edge)
        + (chroma_weight * chroma_loss)
        + (boundary_drift_weight * boundary_drift)
        + (branch_decorrelation_weight * branch_decorrelation)
        + (gate_supervision_weight * gate_supervision)
        + (adv_weight * adv_term)
    )
    return {
        "total": total,
        "hole_l1": hole_l1.detach(),
        "eval_l1": hole_l1.detach(),
        "valid_loss": valid_loss.detach(),
        "valid_l1": valid_l1.detach(),
        "real_valid_l1": real_valid_metric.detach(),
        "ssim": hole_ssim.detach(),
        "perceptual": perceptual.detach(),
        "edge": hole_edge.detach(),
        "chroma": chroma_loss.detach(),
        "boundary_drift": boundary_drift.detach(),
        **seam_metrics,
        "boundary": boundary_loss.detach(),
        "branch_decorrelation": branch_decorrelation.detach(),
        "gate_supervision": gate_supervision.detach(),
        "symmetry": symmetry.detach(),
        "adv_loss": adv_term.detach(),
    }


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_model_inputs(
    batch: Dict[str, torch.Tensor],
    use_soft_input_masks: bool,
    soft_mask_min_radius: int,
    soft_mask_max_radius: int,
    soft_mask_gradient_sensitivity: float,
) -> Dict[str, torch.Tensor]:
    if not use_soft_input_masks:
        return {
            "real_mask": batch["real_mask"],
            "real_masked_image": batch["real_masked_image"],
            "synthetic_mask": batch["synthetic_mask"],
            "synthetic_masked_image": batch["synthetic_masked_image"],
        }

    real_soft_mask = build_soft_context_mask(
        batch["image"],
        batch["real_mask"],
        soft_mask_min_radius,
        soft_mask_max_radius,
        soft_mask_gradient_sensitivity,
    )
    synthetic_soft_mask = build_soft_context_mask(
        batch["image"],
        batch["synthetic_mask"],
        soft_mask_min_radius,
        soft_mask_max_radius,
        soft_mask_gradient_sensitivity,
    )
    return {
        "real_mask": real_soft_mask,
        "real_masked_image": batch["image"] * (1.0 - real_soft_mask),
        "synthetic_mask": synthetic_soft_mask,
        "synthetic_masked_image": batch["image"] * (1.0 - synthetic_soft_mask),
    }


def run_model_passes(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    return_debug_ablations: bool = False,
    use_soft_input_masks: bool = False,
    soft_mask_min_radius: int = 2,
    soft_mask_max_radius: int = 10,
    soft_mask_gradient_sensitivity: float = 1.5,
    model_inputs: Dict[str, torch.Tensor] | None = None,
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor] | None]:
    if model_inputs is None:
        model_inputs = build_model_inputs(
            batch,
            use_soft_input_masks,
            soft_mask_min_radius,
            soft_mask_max_radius,
            soft_mask_gradient_sensitivity,
        )
    real_outputs = model(
        model_inputs["real_masked_image"],
        model_inputs["real_mask"],
        return_debug_ablations=return_debug_ablations,
    )
    synthetic_outputs = None
    if bool(batch["synthetic_mask"].any()):
        synthetic_outputs = model(
            model_inputs["synthetic_masked_image"],
            model_inputs["synthetic_mask"],
            return_debug_ablations=return_debug_ablations,
        )
    return real_outputs, synthetic_outputs


def use_live_progress() -> bool:
    return tqdm is not None and sys.stderr.isatty()


def effective_batch_limit(max_batches: int) -> int | None:
    return None if max_batches <= 0 else int(max_batches)


def effective_total_batches(loader: DataLoader, max_batches: int | None) -> int:
    total_batches = len(loader)
    if max_batches is None:
        return total_batches
    return min(total_batches, max_batches)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    image = tensor.detach().float().clamp(0.0, 1.0).cpu()
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def normalize_preview_map(tensor: torch.Tensor) -> torch.Tensor:
    preview = tensor.detach().float()
    flat = preview.flatten()
    if flat.numel() == 0:
        return torch.zeros_like(preview)
    low = torch.quantile(flat, 0.02)
    high = torch.quantile(flat, 0.98)
    if float((high - low).abs()) < 1e-8:
        low = flat.min()
        high = flat.max()
    if float((high - low).abs()) < 1e-8:
        return torch.zeros_like(preview)
    return ((preview - low) / (high - low)).clamp(0.0, 1.0)


def resize_preview_tensor(tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    return F.interpolate(
        tensor.unsqueeze(0),
        size=size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def feature_summary_to_image(tensor: torch.Tensor, size: tuple[int, int]) -> Image.Image:
    feature = tensor.detach().float()
    feature = resize_preview_tensor(feature, size)
    if feature.shape[0] == 1:
        summary = normalize_preview_map(feature)
        return tensor_to_image(summary)

    # Multi-channel bottleneck tensors are summarized spatially via channel energy so
    # we can inspect where the branch is active without pretending the raw channels
    # are directly RGB-interpretable.
    energy = feature.square().mean(dim=0, keepdim=True).sqrt()
    summary = normalize_preview_map(energy)
    return tensor_to_image(summary)


@torch.no_grad()
def save_validation_previews(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    output_dir: Path,
    epoch: int,
    preview_count: int,
    use_soft_input_masks: bool,
    soft_mask_min_radius: int,
    soft_mask_max_radius: int,
    soft_mask_gradient_sensitivity: float,
) -> int:
    if preview_count <= 0:
        return 0

    model.eval()
    autocast = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if device.type == "cuda" and amp_dtype is not None
        else nullcontext()
    )
    preview_dir = output_dir / "previews" / f"epoch_{epoch:03d}"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale_preview in preview_dir.glob("sample_*.png"):
        stale_preview.unlink()

    saved = 0
    for batch in loader:
        moved = move_batch(batch, device)
        model_inputs = build_model_inputs(
            moved,
            use_soft_input_masks,
            soft_mask_min_radius,
            soft_mask_max_radius,
            soft_mask_gradient_sensitivity,
        )
        with autocast:
            real_outputs, synthetic_outputs = run_model_passes(
                model,
                moved,
                return_debug_ablations=True,
                model_inputs=model_inputs,
            )
        batch_size = moved["image"].shape[0]
        for item_idx in range(batch_size):
            stem = preview_dir / f"sample_{saved:03d}"
            tensor_to_image(moved["image"][item_idx]).save(stem.with_name(stem.name + "_target.png"))
            tensor_to_image(moved["real_mask"][item_idx]).save(stem.with_name(stem.name + "_real_mask.png"))
            tensor_to_image(moved["synthetic_mask"][item_idx]).save(stem.with_name(stem.name + "_synthetic_mask.png"))
            tensor_to_image(moved["real_masked_image"][item_idx]).save(stem.with_name(stem.name + "_real_masked.png"))
            if use_soft_input_masks:
                tensor_to_image(model_inputs["real_mask"][item_idx]).save(stem.with_name(stem.name + "_real_soft_mask.png"))
                tensor_to_image(model_inputs["synthetic_mask"][item_idx]).save(stem.with_name(stem.name + "_synthetic_soft_mask.png"))
                tensor_to_image(model_inputs["real_masked_image"][item_idx]).save(stem.with_name(stem.name + "_real_soft_masked.png"))
                tensor_to_image(model_inputs["synthetic_masked_image"][item_idx]).save(stem.with_name(stem.name + "_synthetic_soft_masked.png"))
            tensor_to_image(real_outputs["restored"][item_idx]).save(stem.with_name(stem.name + "_real_restored.png"))
            tensor_to_image(real_outputs["hole_prediction"][item_idx]).save(stem.with_name(stem.name + "_real_hole_prediction.png"))
            tensor_to_image(real_outputs["base_color_anchor"][item_idx]).save(
                stem.with_name(stem.name + "_real_base_color_anchor.png")
            )
            tensor_to_image(real_outputs["blurred_base_color_anchor"][item_idx]).save(
                stem.with_name(stem.name + "_real_blurred_base_color_anchor.png")
            )
            preview_size = tuple(moved["image"][item_idx].shape[-2:])
            feature_summary_to_image(
                (
                    real_outputs["hole_prediction"][item_idx]
                    - real_outputs["blurred_base_color_anchor"][item_idx]
                ).abs(),
                preview_size,
            ).save(stem.with_name(stem.name + "_real_residual_energy.png"))
            feature_summary_to_image(real_outputs["anchor_confidence"][item_idx], preview_size).save(
                stem.with_name(stem.name + "_real_anchor_confidence.png")
            )
            feature_summary_to_image(real_outputs["prior"][item_idx], preview_size).save(
                stem.with_name(stem.name + "_real_prior_energy.png")
            )
            feature_summary_to_image(real_outputs["mirrored_context"][item_idx], preview_size).save(
                stem.with_name(stem.name + "_real_mirrored_context_energy.png")
            )
            feature_summary_to_image(real_outputs["symmetry_gate"][item_idx], preview_size).save(
                stem.with_name(stem.name + "_real_symmetry_gate.png")
            )
            feature_summary_to_image(real_outputs["validity_map"][item_idx], preview_size).save(
                stem.with_name(stem.name + "_real_validity_map.png")
            )
            feature_summary_to_image(real_outputs["learned_validity_map"][item_idx], preview_size).save(
                stem.with_name(stem.name + "_real_learned_validity_map.png")
            )
            if synthetic_outputs is not None:
                tensor_to_image(moved["synthetic_masked_image"][item_idx]).save(stem.with_name(stem.name + "_synthetic_masked.png"))
                tensor_to_image(synthetic_outputs["restored"][item_idx]).save(stem.with_name(stem.name + "_synthetic_restored.png"))
                tensor_to_image(synthetic_outputs["hole_prediction"][item_idx]).save(stem.with_name(stem.name + "_synthetic_hole_prediction.png"))
                tensor_to_image(synthetic_outputs["base_color_anchor"][item_idx]).save(
                    stem.with_name(stem.name + "_synthetic_base_color_anchor.png")
                )
                tensor_to_image(synthetic_outputs["blurred_base_color_anchor"][item_idx]).save(
                    stem.with_name(stem.name + "_synthetic_blurred_base_color_anchor.png")
                )
                feature_summary_to_image(
                    (
                        synthetic_outputs["hole_prediction"][item_idx]
                        - synthetic_outputs["blurred_base_color_anchor"][item_idx]
                    ).abs(),
                    preview_size,
                ).save(stem.with_name(stem.name + "_synthetic_residual_energy.png"))
                feature_summary_to_image(synthetic_outputs["anchor_confidence"][item_idx], preview_size).save(
                    stem.with_name(stem.name + "_synthetic_anchor_confidence.png")
                )
                tensor_to_image(synthetic_outputs["ablation_local_only"][item_idx]).save(stem.with_name(stem.name + "_synthetic_ablation_local_only.png"))
                tensor_to_image(synthetic_outputs["ablation_local_prior"][item_idx]).save(stem.with_name(stem.name + "_synthetic_ablation_local_prior.png"))
                tensor_to_image(synthetic_outputs["ablation_local_mirrored"][item_idx]).save(stem.with_name(stem.name + "_synthetic_ablation_local_mirrored.png"))
            saved += 1
            if saved >= preview_count:
                return saved
    return saved


@torch.no_grad()
def evaluate(
    model: nn.Module,
    discriminator: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    perceptual_loss: PerceptualLoss,
    adversarial_loss: nn.Module,
    adv_weight: float,
    perceptual_halo_kernel: int,
    boundary_weight: float,
    boundary_kernel: int,
    hole_edge_weight: float,
    chroma_weight: float,
    boundary_drift_weight: float,
    real_ignore_kernel: int,
    branch_decorrelation_weight: float,
    gate_supervision_weight: float,
    use_soft_input_masks: bool,
    soft_mask_min_radius: int,
    soft_mask_max_radius: int,
    soft_mask_gradient_sensitivity: float,
    log_interval: int = 0,
    max_batches: int | None = None,
) -> Dict[str, float]:
    model.eval()
    discriminator.eval()
    metrics = {
        "total": 0.0,
        "hole_l1": 0.0,
        "valid_loss": 0.0,
        "ssim": 0.0,
        "perceptual": 0.0,
        "edge": 0.0,
        "chroma": 0.0,
        "boundary_drift": 0.0,
        "seam_chroma_jump": 0.0,
        "seam_luminance_jump": 0.0,
        "seam_gradient_jump": 0.0,
        "seam_frequency_mismatch": 0.0,
        "boundary": 0.0,
        "branch_decorrelation": 0.0,
        "gate_supervision": 0.0,
        "symmetry": 0.0,
        "adv_loss": 0.0,
    }
    autocast = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if device.type == "cuda" and amp_dtype is not None
        else nullcontext()
    )

    steps = 0
    total_batches = effective_total_batches(loader, max_batches)
    for batch_idx, batch in enumerate(loader, start=1):
        if batch_idx > total_batches:
            break
        batch = move_batch(batch, device)
        with autocast:
            real_outputs, synthetic_outputs = run_model_passes(
                model,
                batch,
                return_debug_ablations=False,
                use_soft_input_masks=use_soft_input_masks,
                soft_mask_min_radius=soft_mask_min_radius,
                soft_mask_max_radius=soft_mask_max_radius,
                soft_mask_gradient_sensitivity=soft_mask_gradient_sensitivity,
            )
            real_loss = compute_real_preservation_loss(
                batch["image"],
                batch["real_mask"],
                real_outputs,
                real_ignore_kernel,
            )
            if synthetic_outputs is None:
                zero = real_loss["valid_l1"].new_tensor(0.0)
                loss_dict = {
                    "total": 0.5 * real_loss["valid_l1"],
                    "hole_l1": zero,
                    "eval_l1": zero,
                    "valid_loss": real_loss["valid_l1"].detach(),
                    "valid_l1": zero,
                    "real_valid_l1": real_loss["valid_l1"].detach(),
                    "ssim": zero,
                    "perceptual": zero,
                    "edge": zero,
                    "chroma": zero,
                    "boundary_drift": zero,
                    "seam_chroma_jump": zero,
                    "seam_luminance_jump": zero,
                    "seam_gradient_jump": zero,
                    "seam_frequency_mismatch": zero,
                    "boundary": zero,
                    "branch_decorrelation": zero,
                    "gate_supervision": zero,
                    "symmetry": zero,
                    "adv_loss": zero,
                }
            else:
                _, fake_disc_input = build_discriminator_inputs(
                    batch["image"],
                    batch["synthetic_mask"],
                    synthetic_outputs["restored"],
                )
                adv_logits = discriminator(fake_disc_input)
                adv_targets = torch.ones_like(adv_logits)
                adv_loss = adversarial_loss(adv_logits, adv_targets)
                loss_dict = compute_supervised_loss(
                    target=batch["image"],
                    real_mask=batch["real_mask"],
                    eval_mask=batch["synthetic_mask"],
                    outputs=synthetic_outputs,
                    perceptual_loss=perceptual_loss,
                    adv_weight=adv_weight,
                    perceptual_halo_kernel=perceptual_halo_kernel,
                    boundary_weight=boundary_weight,
                    boundary_kernel=boundary_kernel,
                    hole_edge_weight=hole_edge_weight,
                    chroma_weight=chroma_weight,
                    boundary_drift_weight=boundary_drift_weight,
                    real_ignore_kernel=real_ignore_kernel,
                    branch_decorrelation_weight=branch_decorrelation_weight,
                    gate_supervision_weight=0.0,
                    real_valid_l1=real_loss["valid_l1"],
                    adv_loss=adv_loss,
                )
        for key in metrics:
            metrics[key] += float(loss_dict[key].detach())
        steps += 1
        if log_interval > 0 and (batch_idx % log_interval == 0 or batch_idx == total_batches):
            print(
                f"[val] step {batch_idx}/{total_batches} "
                f"total={loss_dict['total'].detach().item():.4f} "
                f"hole={loss_dict['hole_l1'].detach().item():.4f} "
                f"perc={loss_dict['perceptual'].detach().item():.4f}",
                flush=True,
            )

    if steps == 0:
        return metrics
    return {key: value / steps for key, value in metrics.items()}


def train_one_epoch(
    model: nn.Module,
    discriminator: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    d_optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    perceptual_loss: PerceptualLoss,
    adversarial_loss: nn.Module,
    accumulation_steps: int,
    epoch: int,
    epochs: int,
    adv_weight: float,
    d_update_interval: int,
    perceptual_halo_kernel: int,
    boundary_weight: float,
    boundary_kernel: int,
    hole_edge_weight: float,
    chroma_weight: float,
    boundary_drift_weight: float,
    real_ignore_kernel: int,
    branch_decorrelation_weight: float,
    gate_supervision_weight: float,
    use_soft_input_masks: bool,
    soft_mask_min_radius: int,
    soft_mask_max_radius: int,
    soft_mask_gradient_sensitivity: float,
    log_interval: int,
    max_batches: int | None,
) -> Dict[str, float]:
    model.train()
    discriminator.train()
    metrics = {
        "total": 0.0,
        "hole_l1": 0.0,
        "valid_loss": 0.0,
        "ssim": 0.0,
        "perceptual": 0.0,
        "edge": 0.0,
        "chroma": 0.0,
        "boundary_drift": 0.0,
        "seam_chroma_jump": 0.0,
        "seam_luminance_jump": 0.0,
        "seam_gradient_jump": 0.0,
        "seam_frequency_mismatch": 0.0,
        "boundary": 0.0,
        "branch_decorrelation": 0.0,
        "gate_supervision": 0.0,
        "symmetry": 0.0,
        "adv_loss": 0.0,
        "d_loss": 0.0,
    }
    steps = 0
    d_steps = 0
    autocast = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if device.type == "cuda" and amp_dtype is not None
        else nullcontext()
    )

    optimizer.zero_grad(set_to_none=True)
    live_progress = use_live_progress()
    total_batches = effective_total_batches(loader, max_batches)
    progress = tqdm(loader, total=total_batches, desc=f"Epoch {epoch}/{epochs}", leave=False) if live_progress else loader
    for batch_idx, batch in enumerate(progress, start=1):
        if batch_idx > total_batches:
            break
        batch = move_batch(batch, device)
        with autocast:
            real_outputs, synthetic_outputs = run_model_passes(
                model,
                batch,
                return_debug_ablations=gate_supervision_weight > 0.0,
                use_soft_input_masks=use_soft_input_masks,
                soft_mask_min_radius=soft_mask_min_radius,
                soft_mask_max_radius=soft_mask_max_radius,
                soft_mask_gradient_sensitivity=soft_mask_gradient_sensitivity,
            )
            real_loss = compute_real_preservation_loss(
                batch["image"],
                batch["real_mask"],
                real_outputs,
                real_ignore_kernel,
            )

        d_loss = real_loss["valid_l1"].new_tensor(0.0)
        should_update_d = synthetic_outputs is not None and (batch_idx - 1) % max(d_update_interval, 1) == 0
        if should_update_d and synthetic_outputs is not None:
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)
            d_optimizer.zero_grad(set_to_none=True)
            with autocast:
                real_disc_input, fake_disc_input = build_discriminator_inputs(
                    batch["image"],
                    batch["synthetic_mask"],
                    synthetic_outputs["restored"],
                )
                real_logits = discriminator(real_disc_input)
                fake_logits = discriminator(fake_disc_input.detach())
                real_targets = torch.full_like(real_logits, 0.9)
                fake_targets = torch.zeros_like(fake_logits)
                d_loss_real = adversarial_loss(real_logits, real_targets)
                d_loss_fake = adversarial_loss(fake_logits, fake_targets)
                d_loss = 0.5 * (d_loss_real + d_loss_fake)
            d_loss.backward()
            d_optimizer.step()
            d_steps += 1

        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)

        with autocast:
            if synthetic_outputs is None:
                zero = real_loss["valid_l1"].new_tensor(0.0)
                loss_dict = {
                    "total": 0.5 * real_loss["valid_l1"],
                    "hole_l1": zero,
                    "eval_l1": zero,
                    "valid_loss": real_loss["valid_l1"].detach(),
                    "valid_l1": zero,
                    "real_valid_l1": real_loss["valid_l1"].detach(),
                    "ssim": zero,
                    "perceptual": zero,
                    "edge": zero,
                    "chroma": zero,
                    "boundary_drift": zero,
                    "seam_chroma_jump": zero,
                    "seam_luminance_jump": zero,
                    "seam_gradient_jump": zero,
                    "seam_frequency_mismatch": zero,
                    "boundary": zero,
                    "branch_decorrelation": zero,
                    "gate_supervision": zero,
                    "symmetry": zero,
                    "adv_loss": zero,
                }
            else:
                _, fake_disc_input = build_discriminator_inputs(
                    batch["image"],
                    batch["synthetic_mask"],
                    synthetic_outputs["restored"],
                )
                adv_logits = discriminator(fake_disc_input)
                adv_targets = torch.ones_like(adv_logits)
                adv_loss = adversarial_loss(adv_logits, adv_targets)
                loss_dict = compute_supervised_loss(
                    target=batch["image"],
                    real_mask=batch["real_mask"],
                    eval_mask=batch["synthetic_mask"],
                    outputs=synthetic_outputs,
                    perceptual_loss=perceptual_loss,
                    adv_weight=adv_weight,
                    perceptual_halo_kernel=perceptual_halo_kernel,
                    boundary_weight=boundary_weight,
                    boundary_kernel=boundary_kernel,
                    hole_edge_weight=hole_edge_weight,
                    chroma_weight=chroma_weight,
                    boundary_drift_weight=boundary_drift_weight,
                    real_ignore_kernel=real_ignore_kernel,
                    branch_decorrelation_weight=branch_decorrelation_weight,
                    gate_supervision_weight=gate_supervision_weight,
                    real_valid_l1=real_loss["valid_l1"],
                    adv_loss=adv_loss,
                )

        scaled_loss = loss_dict["total"] / accumulation_steps
        scaled_loss.backward()

        should_step = batch_idx % accumulation_steps == 0 or batch_idx == total_batches
        if should_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        for key in metrics:
            if key != "d_loss":
                metrics[key] += float(loss_dict[key].detach())
        metrics["d_loss"] += float(d_loss.detach())
        if live_progress:
            progress.set_postfix(
                total=f"{loss_dict['total'].detach().item():.4f}",
                adv=f"{loss_dict['adv_loss'].detach().item():.4f}",
                d=f"{d_loss.detach().item():.4f}",
            )
        elif log_interval > 0:
            if batch_idx % log_interval == 0 or batch_idx == total_batches:
                print(
                    f"[train] epoch {epoch}/{epochs} step {batch_idx}/{total_batches} "
                    f"total={loss_dict['total'].detach().item():.4f} "
                    f"adv={loss_dict['adv_loss'].detach().item():.4f} "
                    f"d={d_loss.detach().item():.4f}",
                    flush=True,
                )
        steps += 1

    for parameter in discriminator.parameters():
        parameter.requires_grad_(True)

    averaged_metrics = {key: value / max(steps, 1) for key, value in metrics.items() if key != "d_loss"}
    averaged_metrics["d_loss"] = metrics["d_loss"] / max(d_steps, 1)
    return averaged_metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    discriminator: nn.Module,
    d_optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    args: argparse.Namespace,
    best_val: float,
) -> None:
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "discriminator_state": discriminator.state_dict(),
        "discriminator_optimizer_state": d_optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_val": best_val,
        "args": serializable_args,
    }
    torch.save(payload, path)


def inspect_module_checkpoint(
    checkpoint_path: Path,
    module: nn.Module,
    device: torch.device,
    label: str,
) -> dict[str, object]:
    state_key = "model_state" if label == "model" else "discriminator_state"
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except FileNotFoundError:
        return {
            "found": False,
            "has_state": False,
            "state_key": state_key,
            "best_val": math.inf,
            "epoch": "unknown",
            "filtered_state": {},
            "missing_keys": [],
            "unexpected_keys": [],
            "skipped_shape_keys": [],
            "has_incompatibility": False,
        }

    if state_key not in ckpt:
        return {
            "found": True,
            "has_state": False,
            "state_key": state_key,
            "best_val": float(ckpt.get("best_val", math.inf)),
            "epoch": ckpt.get("epoch", "unknown"),
            "filtered_state": {},
            "missing_keys": [],
            "unexpected_keys": [],
            "skipped_shape_keys": [],
            "has_incompatibility": True,
        }

    checkpoint_state = ckpt[state_key]
    current_state = module.state_dict()
    filtered_state = {}
    skipped_shape_keys = []
    unexpected_keys = []

    for key, tensor in checkpoint_state.items():
        current_tensor = current_state.get(key)
        if current_tensor is None:
            unexpected_keys.append(key)
            filtered_state[key] = tensor
            continue
        if current_tensor.shape == tensor.shape:
            filtered_state[key] = tensor
        else:
            skipped_shape_keys.append(
                {
                    "key": key,
                    "checkpoint_shape": tuple(tensor.shape),
                    "model_shape": tuple(current_tensor.shape),
                }
            )

    missing_keys = [key for key in current_state.keys() if key not in filtered_state]
    has_incompatibility = bool(skipped_shape_keys) or bool(missing_keys) or bool(unexpected_keys)
    return {
        "found": True,
        "has_state": True,
        "state_key": state_key,
        "best_val": float(ckpt.get("best_val", math.inf)),
        "epoch": ckpt.get("epoch", "unknown"),
        "filtered_state": filtered_state,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "skipped_shape_keys": skipped_shape_keys,
        "has_incompatibility": has_incompatibility,
    }


def load_module_checkpoint(
    checkpoint_path: Path,
    module: nn.Module,
    device: torch.device,
    label: str,
) -> tuple[float, bool]:
    inspection = inspect_module_checkpoint(checkpoint_path, module, device, label)
    if not inspection["found"]:
        print(f"No {label} checkpoint found at {checkpoint_path}; starting from current weights.")
        return math.inf, False
    if not inspection["has_state"]:
        raise KeyError(str(inspection["state_key"]))

    skipped_shape_keys = inspection["skipped_shape_keys"]
    if skipped_shape_keys:
        print(f"{label.capitalize()} checkpoint load skipped shape-mismatched keys:")
        for item in skipped_shape_keys:
            print(
                f"  {item['key']}: checkpoint_shape={item['checkpoint_shape']} "
                f"model_shape={item['model_shape']}"
            )

    incompatible = module.load_state_dict(inspection["filtered_state"], strict=False)
    print(f"{label.capitalize()} checkpoint load missing_keys={list(incompatible.missing_keys)}")
    print(f"{label.capitalize()} checkpoint load unexpected_keys={list(incompatible.unexpected_keys)}")
    has_incompatibility = bool(skipped_shape_keys) or bool(incompatible.missing_keys) or bool(incompatible.unexpected_keys)
    return float(inspection["best_val"]), has_incompatibility


def load_best_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    device: torch.device,
) -> tuple[float, bool]:
    try:
        best_val, _ = load_module_checkpoint(checkpoint_path, model, device, label="model")
    except KeyError:
        print(f"Checkpoint at {checkpoint_path} is missing model_state; starting from current weights.")
        return math.inf, False
    except FileNotFoundError:
        return math.inf, False

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    best_val = float(ckpt.get("best_val", math.inf))
    epoch = ckpt.get("epoch", "unknown")
    print(f"Loaded fine-tuning checkpoint: {checkpoint_path.name} (epoch={epoch}, best_val={best_val})")
    return best_val, True


def try_restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    state_dict: dict | None,
    label: str,
) -> None:
    if state_dict is None:
        return
    saved_groups = state_dict.get("param_groups", [])
    if saved_groups and len(saved_groups) != len(optimizer.param_groups):
        print(
            f"Skipped {label} state restore because parameter-group count changed: "
            f"checkpoint={len(saved_groups)} current={len(optimizer.param_groups)}"
        )
        return
    try:
        optimizer.load_state_dict(state_dict)
    except ValueError as exc:
        print(f"Skipped {label} state restore: {exc}")
    else:
        print(f"Restored {label} state.")


def configure_trainable_generator_modules(
    model: RestorationArch,
    base_lr: float,
    context_lr_scale: float,
    bottleneck_lr_scale: float,
    mode: str,
) -> list[dict[str, object]]:
    if mode == "compatible-finetune":
        trainable_groups = [
            ("decoder", model.decoder, base_lr),
            ("dictionary_out_proj", model.dictionary.out_proj, base_lr * context_lr_scale),
            ("symmetry_fusion_proj", model.symmetry_gate.fusion_proj, base_lr * context_lr_scale),
        ]
    elif mode == "bottleneck-refresh":
        trainable_groups = [
            ("structure_restorer", model.bottleneck_blocks, base_lr * bottleneck_lr_scale),
            ("dictionary", model.dictionary, base_lr * context_lr_scale * bottleneck_lr_scale),
            ("symmetry_gate", model.symmetry_gate, base_lr * context_lr_scale * bottleneck_lr_scale),
            ("decoder", model.decoder, base_lr),
        ]
    elif mode == "full":
        trainable_groups = [
            ("encoder", model.encoder, base_lr),
            ("structure_restorer", model.bottleneck_blocks, base_lr * bottleneck_lr_scale),
            ("dictionary", model.dictionary, base_lr * context_lr_scale * bottleneck_lr_scale),
            ("symmetry_gate", model.symmetry_gate, base_lr * context_lr_scale * bottleneck_lr_scale),
            ("decoder", model.decoder, base_lr),
        ]
    else:
        raise ValueError(f"Unsupported generator training mode: {mode}")

    optimizer_groups: list[dict[str, object]] = []
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, module, lr in trainable_groups:
        parameters = list(module.parameters())
        for parameter in parameters:
            parameter.requires_grad_(True)
        optimizer_groups.append({"params": parameters, "lr": lr, "name": name})

    return optimizer_groups


def choose_generator_training_mode(
    resume_from: str,
    checkpoints_dir: Path,
    model: RestorationArch,
    device: torch.device,
    requested_mode: str = "auto",
) -> tuple[str, str]:
    if requested_mode != "auto":
        return requested_mode, f"User override via --generator-training-mode {requested_mode}."

    if resume_from == "none":
        return "full", "No checkpoint requested; training the full generator."

    primary_checkpoint_name = "latest.pt" if resume_from == "latest" else "best.pt"
    primary_checkpoint_path = checkpoints_dir / primary_checkpoint_name
    primary_inspection = inspect_module_checkpoint(primary_checkpoint_path, model, device, label="model")
    if primary_inspection["found"] and primary_inspection["has_state"]:
        if not primary_inspection["has_incompatibility"]:
            return "compatible-finetune", f"{primary_checkpoint_name} is fully compatible; using lighter fine-tuning."
        return "full", f"{primary_checkpoint_name} has key or shape mismatches; training the full generator."

    if resume_from == "latest":
        fallback_checkpoint_path = checkpoints_dir / "best.pt"
        fallback_inspection = inspect_module_checkpoint(fallback_checkpoint_path, model, device, label="model")
        if fallback_inspection["found"] and fallback_inspection["has_state"] and not fallback_inspection["has_incompatibility"]:
            return "compatible-finetune", "latest.pt was unavailable; best.pt is fully compatible, so using lighter fine-tuning."

    return "full", f"{primary_checkpoint_name} is unavailable or missing model_state; training the full generator."


def load_latest_training_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    discriminator: nn.Module,
    d_optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
) -> tuple[int, float, bool]:
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except FileNotFoundError:
        return 1, math.inf, False

    if "model_state" not in ckpt:
        print(f"Checkpoint at {checkpoint_path} is missing model_state; skipping auto-resume.")
        return 1, math.inf, False

    _, model_shape_mismatch = load_module_checkpoint(checkpoint_path, model, device, label="model")
    discriminator_shape_mismatch = False
    if "discriminator_state" in ckpt:
        try:
            _, discriminator_shape_mismatch = load_module_checkpoint(
                checkpoint_path,
                discriminator,
                device,
                label="discriminator",
            )
        except KeyError:
            print("Checkpoint discriminator state is missing; keeping current discriminator weights.")

    if model_shape_mismatch:
        print("Skipped generator optimizer state restore because model checkpoint keys/shapes changed.")
    else:
        try_restore_optimizer_state(optimizer, ckpt.get("optimizer_state"), "generator optimizer")

    if discriminator_shape_mismatch:
        print("Skipped discriminator optimizer state restore because discriminator checkpoint keys/shapes changed.")
    else:
        try_restore_optimizer_state(d_optimizer, ckpt.get("discriminator_optimizer_state"), "discriminator optimizer")
    try_restore_optimizer_state(scheduler, ckpt.get("scheduler_state"), "scheduler")

    resume_epoch = int(ckpt.get("epoch", 0))
    best_val = float(ckpt.get("best_val", math.inf))
    print(f"Auto-resumed from {checkpoint_path.name} (epoch={resume_epoch}, best_val={best_val})")
    return resume_epoch + 1, best_val, True


def maybe_resume_training(
    resume_from: str,
    checkpoints_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    discriminator: nn.Module,
    d_optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
) -> tuple[int, float, bool, str]:
    if resume_from == "none":
        return 1, math.inf, False, "none"

    checkpoint_name = "latest.pt" if resume_from == "latest" else "best.pt"
    checkpoint_path = checkpoints_dir / checkpoint_name
    start_epoch, best_val, resumed = load_latest_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        discriminator,
        d_optimizer,
        scheduler,
        device,
    )
    return start_epoch, best_val, resumed, checkpoint_name

def configure_runtime() -> tuple[torch.device, torch.dtype | None]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = torch.device("cpu")
        amp_dtype = None
    return device, amp_dtype


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    dirs = resolve_dirs(args)
    device, amp_dtype = configure_runtime()
    train_loader, val_loader = build_loaders(args, dirs)
    model = RestorationArch(
        ArchConfig(
            input_size=args.crop_size,
            base_channels=64,
            bottleneck_channels=256,
            dictionary_atoms=512,
            dictionary_dim=256,
            dictionary_top_k=4,
            transformer_depth=4,
            transformer_heads=8,
            ffc_blocks=6,
            use_base_color_anchor=not args.ablate_base_color_anchor,
            use_privileged_dictionary=not args.ablate_privileged_dictionary,
            use_symmetry_gate=not args.ablate_symmetry_gate,
            use_mask_aware_attention=not args.ablate_mask_aware_attention,
        )
    ).to(device)
    model.branch_dropout_prob = args.branch_dropout_prob
    perceptual_loss = PerceptualLoss().to(device)
    perceptual_loss.eval()
    discriminator = LightweightPatchGAN(in_channels=3).to(device)
    adversarial_loss = nn.BCEWithLogitsLoss().to(device)
    generator_training_mode, generator_training_reason = choose_generator_training_mode(
        args.resume_from,
        args.checkpoints,
        model,
        device,
        requested_mode=args.generator_training_mode,
    )
    generator_param_groups = configure_trainable_generator_modules(
        model,
        base_lr=args.lr,
        context_lr_scale=args.context_lr_scale,
        bottleneck_lr_scale=args.bottleneck_lr_scale,
        mode=generator_training_mode,
    )
    optimizer = torch.optim.AdamW(
        generator_param_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    d_optimizer = torch.optim.AdamW(
        discriminator.parameters(),
        lr=args.d_lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )
    start_epoch, best_val, resumed, resumed_from = maybe_resume_training(
        args.resume_from,
        args.checkpoints,
        model,
        optimizer,
        discriminator,
        d_optimizer,
        scheduler,
        device,
    )
    if not resumed and args.resume_from != "none":
        best_val, best_loaded = load_best_checkpoint(args.checkpoints / "best.pt", model, device)
        resumed_from = "best.pt" if best_loaded else "none"
    elif not resumed:
        resumed_from = "none"

    csv_logger = CSVMetricLogger(args.checkpoints / "training_metrics.csv")
    end_epoch = start_epoch + args.epochs - 1
    effective_chroma_weight = 0.0 if args.ablate_chroma_loss else args.chroma_weight
    effective_boundary_drift_weight = 0.0 if args.ablate_boundary_drift_loss else args.boundary_drift_weight

    run_manifest = {
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "crop_size": args.crop_size,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "num_workers": args.num_workers,
        "generator_lr": args.lr,
        "discriminator_lr": args.d_lr,
        "adv_weight": args.adv_weight,
        "d_update_interval": args.d_update_interval,
        "perceptual_halo_kernel": args.perceptual_halo_kernel,
        "boundary_weight": args.boundary_weight,
        "boundary_kernel": args.boundary_kernel,
        "hole_edge_weight": args.hole_edge_weight,
        "chroma_weight": effective_chroma_weight,
        "boundary_drift_weight": effective_boundary_drift_weight,
        "real_ignore_kernel": args.real_ignore_kernel,
        "use_soft_input_masks": args.use_soft_input_masks,
        "soft_mask_min_radius": args.soft_mask_min_radius,
        "soft_mask_max_radius": args.soft_mask_max_radius,
        "soft_mask_gradient_sensitivity": args.soft_mask_gradient_sensitivity,
        "train_real_morphology_synthetic_prob": args.real_morphology_synthetic_prob,
        "val_real_morphology_synthetic_prob": 0.0,
        "branch_dropout_prob": args.branch_dropout_prob,
        "branch_decorrelation_weight": args.branch_decorrelation_weight,
        "gate_supervision_weight": args.gate_supervision_weight,
        "ablate_chroma_loss": args.ablate_chroma_loss,
        "ablate_boundary_drift_loss": args.ablate_boundary_drift_loss,
        "ablate_base_color_anchor": args.ablate_base_color_anchor,
        "ablate_privileged_dictionary": args.ablate_privileged_dictionary,
        "ablate_symmetry_gate": args.ablate_symmetry_gate,
        "ablate_mask_aware_attention": args.ablate_mask_aware_attention,
        "context_lr_scale": args.context_lr_scale,
        "context_lr": args.lr * args.context_lr_scale,
        "bottleneck_lr_scale": args.bottleneck_lr_scale,
        "bottleneck_lr": args.lr * args.bottleneck_lr_scale,
        "bottleneck_context_lr": args.lr * args.context_lr_scale * args.bottleneck_lr_scale,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "preview_count": args.preview_count,
        "preview_only": args.preview_only,
        "discriminator_input": "composite_rgb",
        "resume_from": args.resume_from,
        "resume_checkpoint": resumed_from,
        "generator_training_mode_requested": args.generator_training_mode,
        "generator_training_mode": generator_training_mode,
        "generator_training_reason": generator_training_reason,
        "start_epoch": start_epoch,
        "end_epoch": end_epoch,
        "epochs_this_run": args.epochs,
        "trainable_groups": [group["name"] for group in generator_param_groups],
        "scheduler_metric": "hole_l1 + 0.25 * perceptual + 0.15 * boundary + 0.1 * valid_loss",
        "image_dir": str(dirs["image_dir"]),
        "mask_dir": str(dirs["mask_dir"]),
    }
    (args.checkpoints / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    print(f"Training on {device} with AMP dtype={amp_dtype}", flush=True)
    effective_train_batches = effective_total_batches(train_loader, effective_batch_limit(args.max_train_batches))
    effective_val_batches = effective_total_batches(val_loader, effective_batch_limit(args.max_val_batches))
    print(
        f"Train batches: {effective_train_batches}/{len(train_loader)} | "
        f"Val batches: {effective_val_batches}/{len(val_loader)}",
        flush=True,
    )
    print(f"Generator training mode: {generator_training_mode} ({generator_training_reason})", flush=True)
    group_summary = ", ".join(f"{group['name']}@{group['lr']:.6g}" for group in generator_param_groups)
    print(f"Trainable generator groups: {group_summary}", flush=True)

    if args.preview_only:
        val_metrics = evaluate(
            model,
            discriminator,
            val_loader,
            device,
            amp_dtype,
            perceptual_loss,
            adversarial_loss,
            args.adv_weight,
            args.perceptual_halo_kernel,
            args.boundary_weight,
            args.boundary_kernel,
            args.hole_edge_weight,
            effective_chroma_weight,
            effective_boundary_drift_weight,
            args.real_ignore_kernel,
            args.branch_decorrelation_weight,
            args.gate_supervision_weight,
            args.use_soft_input_masks,
            args.soft_mask_min_radius,
            args.soft_mask_max_radius,
            args.soft_mask_gradient_sensitivity,
            args.log_interval,
            effective_batch_limit(args.max_val_batches),
        )
        preview_epoch = max(start_epoch - 1, 0)
        if args.preview_count > 0:
            saved_preview_count = save_validation_previews(
                model,
                val_loader,
                device,
                amp_dtype,
                args.checkpoints,
                preview_epoch,
                args.preview_count,
                args.use_soft_input_masks,
                args.soft_mask_min_radius,
                args.soft_mask_max_radius,
                args.soft_mask_gradient_sensitivity,
            )
            print(f"Saved {saved_preview_count} validation preview samples.", flush=True)
        print(
            f"preview_only checkpoint_epoch={preview_epoch:03d} "
            f"val_total={val_metrics['total']:.4f} "
            f"val_score={reconstruction_score(val_metrics):.4f} "
            f"hole={val_metrics['hole_l1']:.4f} "
            f"perc={val_metrics['perceptual']:.4f} "
            f"boundary={val_metrics['boundary']:.4f}",
            flush=True,
        )
        return

    for epoch in range(start_epoch, end_epoch + 1):
        train_metrics = train_one_epoch(
            model,
            discriminator,
            train_loader,
            optimizer,
            d_optimizer,
            device,
            amp_dtype,
            perceptual_loss,
            adversarial_loss,
            args.accumulation_steps,
            epoch,
            end_epoch,
            args.adv_weight,
            args.d_update_interval,
            args.perceptual_halo_kernel,
            args.boundary_weight,
            args.boundary_kernel,
            args.hole_edge_weight,
            effective_chroma_weight,
            effective_boundary_drift_weight,
            args.real_ignore_kernel,
            args.branch_decorrelation_weight,
            args.gate_supervision_weight,
            args.use_soft_input_masks,
            args.soft_mask_min_radius,
            args.soft_mask_max_radius,
            args.soft_mask_gradient_sensitivity,
            args.log_interval,
            effective_batch_limit(args.max_train_batches),
        )
        val_metrics = evaluate(
            model,
            discriminator,
            val_loader,
            device,
            amp_dtype,
            perceptual_loss,
            adversarial_loss,
            args.adv_weight,
            args.perceptual_halo_kernel,
            args.boundary_weight,
            args.boundary_kernel,
            args.hole_edge_weight,
            effective_chroma_weight,
            effective_boundary_drift_weight,
            args.real_ignore_kernel,
            args.branch_decorrelation_weight,
            args.gate_supervision_weight,
            args.use_soft_input_masks,
            args.soft_mask_min_radius,
            args.soft_mask_max_radius,
            args.soft_mask_gradient_sensitivity,
            args.log_interval,
            effective_batch_limit(args.max_val_batches),
        )
        val_score = reconstruction_score(val_metrics)

        if args.preview_count > 0:
            saved_preview_count = save_validation_previews(
                model,
                val_loader,
                device,
                amp_dtype,
                args.checkpoints,
                epoch,
                args.preview_count,
                args.use_soft_input_masks,
                args.soft_mask_min_radius,
                args.soft_mask_max_radius,
                args.soft_mask_gradient_sensitivity,
            )
            print(f"Saved {saved_preview_count} validation preview samples.", flush=True)

        print(
            f"epoch={epoch:03d} "
            f"train_total={train_metrics['total']:.4f} "
            f"d_loss={train_metrics['d_loss']:.4f} "
            f"adv={train_metrics['adv_loss']:.4f} "
            f"val_total={val_metrics['total']:.4f} "
            f"val_score={val_score:.4f} "
            f"hole={val_metrics['hole_l1']:.4f} "
            f"perc={val_metrics['perceptual']:.4f} "
            f"boundary={val_metrics['boundary']:.4f}",
            flush=True,
        )
        csv_logger.write(
            {
                "epoch": epoch,
                "train_total": train_metrics["total"],
                "train_hole_l1": train_metrics["hole_l1"],
                "train_valid_loss": train_metrics["valid_loss"],
                "train_perceptual": train_metrics["perceptual"],
                "train_ssim": train_metrics["ssim"],
                "train_edge": train_metrics["edge"],
                "train_chroma": train_metrics["chroma"],
                "train_boundary_drift": train_metrics["boundary_drift"],
                "train_seam_chroma_jump": train_metrics["seam_chroma_jump"],
                "train_seam_luminance_jump": train_metrics["seam_luminance_jump"],
                "train_seam_gradient_jump": train_metrics["seam_gradient_jump"],
                "train_seam_frequency_mismatch": train_metrics["seam_frequency_mismatch"],
                "train_branch_decorrelation": train_metrics["branch_decorrelation"],
                "train_gate_supervision": train_metrics["gate_supervision"],
                "train_symmetry": train_metrics["symmetry"],
                "train_adv_loss": train_metrics["adv_loss"],
                "train_d_loss": train_metrics["d_loss"],
                "val_total": val_metrics["total"],
                "val_hole_l1": val_metrics["hole_l1"],
                "val_valid_loss": val_metrics["valid_loss"],
                "val_perceptual": val_metrics["perceptual"],
                "val_ssim": val_metrics["ssim"],
                "val_edge": val_metrics["edge"],
                "val_chroma": val_metrics["chroma"],
                "val_boundary_drift": val_metrics["boundary_drift"],
                "val_seam_chroma_jump": val_metrics["seam_chroma_jump"],
                "val_seam_luminance_jump": val_metrics["seam_luminance_jump"],
                "val_seam_gradient_jump": val_metrics["seam_gradient_jump"],
                "val_seam_frequency_mismatch": val_metrics["seam_frequency_mismatch"],
                "val_branch_decorrelation": val_metrics["branch_decorrelation"],
                "val_gate_supervision": val_metrics["gate_supervision"],
                "val_symmetry": val_metrics["symmetry"],
            }
        )

        is_best = val_score < best_val
        if is_best:
            best_val = val_score

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_score)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != prev_lr:
            print(f"Learning rate reduced to {new_lr:.6g}")

        save_checkpoint(
            args.checkpoints / "latest.pt",
            model,
            optimizer,
            discriminator,
            d_optimizer,
            scheduler,
            epoch,
            args,
            best_val,
        )
        if epoch % args.save_every == 0:
            save_checkpoint(
                args.checkpoints / f"epoch_{epoch:03d}.pt",
                model,
                optimizer,
                discriminator,
                d_optimizer,
                scheduler,
                epoch,
                args,
                best_val,
            )
        if is_best:
            save_checkpoint(
                args.checkpoints / "best.pt",
                model,
                optimizer,
                discriminator,
                d_optimizer,
                scheduler,
                epoch,
                args,
                best_val,
            )


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    mp.freeze_support()
    mp.set_start_method("spawn", force=True)
    main()
