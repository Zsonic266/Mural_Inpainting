"""
Windows-native mural dataset utilities for PyTorch training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _discover_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path]]:
    image_map = {path.stem: path for path in image_dir.iterdir() if path.suffix.lower() in IMG_EXTS}
    mask_map = {path.stem: path for path in mask_dir.iterdir() if path.suffix.lower() in IMG_EXTS}
    shared = sorted(set(image_map) & set(mask_map))
    if not shared:
        raise FileNotFoundError(f"No image/mask basename matches found in {image_dir} and {mask_dir}.")
    return [(image_map[key], mask_map[key]) for key in shared]


def _to_tensor(image: Image.Image, channels: int) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32)
    if channels == 1:
        if array.ndim == 3:
            array = array[..., 0]
        array = array[..., None]
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return tensor / 255.0


@dataclass
class DatasetConfig:
    crop_size: int = 512
    horizontal_flip: bool = True
    is_train: bool = True
    synthetic_seed: int = 42
    use_synthetic_masks: bool = True
    real_morphology_synthetic_prob: float = 0.0
    real_morphology_min_area: int = 32
    real_morphology_max_area: int = 32768
    real_morphology_min_scale: float = 0.65
    real_morphology_max_scale: float = 1.35
    real_morphology_rotation_degrees: float = 25.0
    real_morphology_morph_jitter: int = 2


class MuralRestorationDataset(Dataset):
    def __init__(self, image_dir: str | Path, mask_dir: str | Path, config: DatasetConfig | None = None) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.config = config or DatasetConfig()
        self.samples = _discover_pairs(self.image_dir, self.mask_dir)
        self.real_morphology_components = (
            self._extract_real_morphology_components()
            if self.config.real_morphology_synthetic_prob > 0.0
            else []
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_pair(self, index: int) -> Tuple[Image.Image, Image.Image]:
        image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        return image, mask

    def _mask_rng(self, index: int) -> np.random.Generator:
        if self.config.is_train:
            return np.random.default_rng()
        return np.random.default_rng(self.config.synthetic_seed + index)

    def _extract_real_morphology_components(self) -> List[np.ndarray]:
        components: List[np.ndarray] = []
        min_area = max(1, int(self.config.real_morphology_min_area))
        max_area = max(min_area, int(self.config.real_morphology_max_area))
        for _, mask_path in self.samples:
            mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            binary = (mask > 127).astype(np.uint8)
            if int(binary.sum()) == 0:
                continue
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for label_idx in range(1, num_labels):
                area = int(stats[label_idx, cv2.CC_STAT_AREA])
                if area < min_area or area > max_area:
                    continue
                left = int(stats[label_idx, cv2.CC_STAT_LEFT])
                top = int(stats[label_idx, cv2.CC_STAT_TOP])
                width = int(stats[label_idx, cv2.CC_STAT_WIDTH])
                height = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
                if width < 2 or height < 2:
                    continue
                crop = (labels[top : top + height, left : left + width] == label_idx).astype(np.uint8)
                if int(crop.sum()) >= min_area:
                    components.append(crop)
        return components

    def _draw_real_morphology_component(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
        width: int,
        height: int,
    ) -> bool:
        if not self.real_morphology_components:
            return False

        component = self.real_morphology_components[int(rng.integers(0, len(self.real_morphology_components)))]
        comp_h, comp_w = component.shape
        max_scale = min(
            float(self.config.real_morphology_max_scale),
            max(1.0, (0.8 * width) / max(comp_w, 1)),
            max(1.0, (0.8 * height) / max(comp_h, 1)),
        )
        min_scale = min(float(self.config.real_morphology_min_scale), max_scale)
        scale = float(rng.uniform(min_scale, max_scale))
        resized_w = max(2, int(round(comp_w * scale)))
        resized_h = max(2, int(round(comp_h * scale)))
        resized = cv2.resize(component, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)

        angle_limit = abs(float(self.config.real_morphology_rotation_degrees))
        angle = float(rng.uniform(-angle_limit, angle_limit)) if angle_limit > 0.0 else 0.0
        center = (float(resized_w - 1) / 2.0, float(resized_h - 1) / 2.0)
        rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            resized * 255,
            rotation,
            (resized_w, resized_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        transformed = (rotated > 127).astype(np.uint8)

        jitter = max(0, int(self.config.real_morphology_morph_jitter))
        if jitter > 0 and bool(rng.integers(0, 2)):
            iterations = int(rng.integers(1, jitter + 1))
            kernel = np.ones((3, 3), dtype=np.uint8)
            if bool(rng.integers(0, 2)):
                transformed = cv2.dilate(transformed, kernel, iterations=iterations)
            else:
                transformed = cv2.erode(transformed, kernel, iterations=iterations)

        ys, xs = np.where(transformed > 0)
        if ys.size == 0 or xs.size == 0:
            return False
        transformed = transformed[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        comp_h, comp_w = transformed.shape
        if comp_h > height or comp_w > width:
            return False

        top = int(rng.integers(0, height - comp_h + 1))
        left = int(rng.integers(0, width - comp_w + 1))
        existing = mask[top : top + comp_h, left : left + comp_w]
        mask[top : top + comp_h, left : left + comp_w] = np.maximum(existing, transformed * 255)
        return True

    def _draw_tapered_scratch(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
        width: int,
        height: int,
    ) -> None:
        point_count = int(rng.integers(2, 5))
        points = [(int(rng.integers(0, width)), int(rng.integers(0, height)))]
        for _ in range(point_count - 1):
            step_x = int(rng.integers(-width // 3, width // 3 + 1))
            step_y = int(rng.integers(-height // 3, height // 3 + 1))
            prev_x, prev_y = points[-1]
            next_x = int(np.clip(prev_x + step_x, 0, width - 1))
            next_y = int(np.clip(prev_y + step_y, 0, height - 1))
            points.append((next_x, next_y))

        base_thickness = int(rng.integers(max(2, width // 192), max(5, width // 72)))
        for segment_idx in range(len(points) - 1):
            taper = 1.0 - (0.5 * (segment_idx / max(len(points) - 1, 1)))
            thickness = max(1, int(round(base_thickness * taper)))
            cv2.line(mask, points[segment_idx], points[segment_idx + 1], color=255, thickness=thickness)

    def _draw_chipped_region(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
        width: int,
        height: int,
    ) -> None:
        center_x = float(rng.integers(0, width))
        center_y = float(rng.integers(0, height))
        radius = float(rng.integers(max(12, width // 36), max(20, width // 14)))
        vertex_count = int(rng.integers(6, 11))
        base_angles = np.linspace(0.0, 2.0 * np.pi, vertex_count, endpoint=False)
        angle_jitter = rng.uniform(-np.pi / vertex_count, np.pi / vertex_count, size=vertex_count)
        radii = radius * rng.uniform(0.55, 1.15, size=vertex_count)
        xs = center_x + radii * np.cos(base_angles + angle_jitter)
        ys = center_y + radii * np.sin(base_angles + angle_jitter)
        polygon = np.stack([xs, ys], axis=1)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [polygon.astype(np.int32)], color=255)

    def _draw_flake_cluster(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
        width: int,
        height: int,
    ) -> None:
        cluster_center = np.array(
            [float(rng.integers(0, width)), float(rng.integers(0, height))],
            dtype=np.float32,
        )
        flake_count = int(rng.integers(3, 8))
        spread = float(rng.integers(max(8, width // 64), max(16, width // 20)))
        for _ in range(flake_count):
            offset = rng.normal(0.0, spread, size=2)
            center = cluster_center + offset
            center = np.clip(center, [0.0, 0.0], [width - 1.0, height - 1.0]).astype(np.int32)
            axis_x = int(rng.integers(max(4, width // 96), max(10, width // 38)))
            axis_y = int(rng.integers(max(4, height // 96), max(10, height // 38)))
            angle = float(rng.integers(0, 180))
            cv2.ellipse(mask, tuple(center.tolist()), (axis_x, axis_y), angle, 0, 360, color=255, thickness=-1)

    def _draw_irregular_erosion(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
        width: int,
        height: int,
    ) -> None:
        patch_w = int(rng.integers(max(24, width // 18), max(48, width // 6)))
        patch_h = int(rng.integers(max(24, height // 18), max(48, height // 6)))
        top = int(rng.integers(0, max(1, height - patch_h + 1)))
        left = int(rng.integers(0, max(1, width - patch_w + 1)))
        noise = rng.random((patch_h, patch_w), dtype=np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=float(rng.uniform(1.5, 4.0)))
        threshold = float(rng.uniform(0.45, 0.62))
        irregular = (noise > threshold).astype(np.uint8) * 255
        ellipse_mask = np.zeros_like(irregular)
        center = (patch_w // 2, patch_h // 2)
        axes = (max(8, patch_w // 2), max(8, patch_h // 2))
        cv2.ellipse(ellipse_mask, center, axes, float(rng.integers(0, 180)), 0, 360, color=255, thickness=-1)
        irregular = cv2.bitwise_and(irregular, ellipse_mask)
        existing = mask[top : top + patch_h, left : left + patch_w]
        mask[top : top + patch_h, left : left + patch_w] = np.maximum(existing, irregular)

    def _draw_blob(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
        width: int,
        height: int,
    ) -> None:
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axis_x = int(rng.integers(max(6, width // 96), max(18, width // 24)))
        axis_y = int(rng.integers(max(6, height // 96), max(18, height // 24)))
        angle = float(rng.integers(0, 180))
        cv2.ellipse(mask, center, (axis_x, axis_y), angle, 0, 360, color=255, thickness=-1)

    def _draw_raw_synthetic_mask(
        self,
        shape: Tuple[int, int],
        rng: np.random.Generator,
    ) -> np.ndarray:
        height, width = shape
        mask = np.zeros((height, width), dtype=np.uint8)

        scratch_count = int(rng.integers(1, 4))
        chipped_count = int(rng.integers(1, 4))
        cluster_count = int(rng.integers(1, 4))
        erosion_count = int(rng.integers(1, 3))
        blob_count = int(rng.integers(1, 4))

        for _ in range(scratch_count):
            self._draw_tapered_scratch(mask, rng, width, height)

        for _ in range(chipped_count):
            self._draw_chipped_region(mask, rng, width, height)

        for _ in range(cluster_count):
            self._draw_flake_cluster(mask, rng, width, height)

        for _ in range(erosion_count):
            self._draw_irregular_erosion(mask, rng, width, height)

        for _ in range(blob_count):
            self._draw_blob(mask, rng, width, height)

        if self.real_morphology_components and rng.random() < float(self.config.real_morphology_synthetic_prob):
            component_count = int(rng.integers(1, 4))
            for _ in range(component_count):
                self._draw_real_morphology_component(mask, rng, width, height)

        kernel_size = int(rng.choice([3, 5, 7]))
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        if bool(rng.integers(0, 2)):
            mask = cv2.dilate(mask, kernel, iterations=int(rng.integers(1, 3)))
        if bool(rng.integers(0, 2)):
            mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), sigmaX=0)
        return (mask > 127).astype(np.uint8)

    def _generate_synthetic_mask(self, shape: Tuple[int, int], index: int) -> torch.Tensor:
        min_area = max(32, (shape[0] * shape[1]) // 512)
        fallback = np.zeros(shape, dtype=np.uint8)
        for attempt in range(8):
            if self.config.is_train:
                rng = np.random.default_rng()
            else:
                rng = np.random.default_rng(self.config.synthetic_seed + index + (attempt * 9973))
            synthetic_mask = self._draw_raw_synthetic_mask(shape, rng)
            if int(synthetic_mask.sum()) >= min_area:
                return torch.from_numpy(synthetic_mask[None, ...].astype(np.float32))
            fallback = synthetic_mask
        return torch.from_numpy(fallback[None, ...].astype(np.float32))

    def _resize_if_needed(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        crop = self.config.crop_size
        width, height = image.size
        if min(width, height) >= crop:
            return image, mask
        scale = crop / float(min(width, height))
        new_size = (int(round(width * scale)), int(round(height * scale)))
        image = image.resize(new_size, Image.Resampling.BICUBIC)
        mask = mask.resize(new_size, Image.Resampling.NEAREST)
        return image, mask

    def _random_crop(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        crop = self.config.crop_size
        width, height = image.size
        left = random.randint(0, width - crop)
        top = random.randint(0, height - crop)
        box = (left, top, left + crop, top + crop)
        return image.crop(box), mask.crop(box)

    def _center_crop(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        crop = self.config.crop_size
        width, height = image.size
        left = max((width - crop) // 2, 0)
        top = max((height - crop) // 2, 0)
        box = (left, top, left + crop, top + crop)
        return image.crop(box), mask.crop(box)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image, mask = self._load_pair(index)
        image, mask = self._resize_if_needed(image, mask)
        if self.config.is_train:
            image, mask = self._random_crop(image, mask)
        else:
            image, mask = self._center_crop(image, mask)

        if self.config.is_train and self.config.horizontal_flip and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        image_t = _to_tensor(image, channels=3)
        real_mask = _to_tensor(mask, channels=1)
        real_mask = (real_mask > 0.5).float()
        if self.config.use_synthetic_masks:
            synthetic_mask = self._generate_synthetic_mask((image_t.shape[1], image_t.shape[2]), index)
        else:
            synthetic_mask = torch.zeros_like(real_mask)
        # Synthetic supervision is defined only over intact pixels so it never asks
        # the loss to reconstruct unknown mural content under natural damage.
        synthetic_mask = synthetic_mask * (1.0 - real_mask)
        real_masked_image = image_t * (1.0 - real_mask)
        synthetic_masked_image = image_t * (1.0 - synthetic_mask)

        return {
            "image": image_t,
            "real_mask": real_mask,
            "synthetic_mask": synthetic_mask,
            "real_masked_image": real_masked_image,
            "synthetic_masked_image": synthetic_masked_image,
        }
