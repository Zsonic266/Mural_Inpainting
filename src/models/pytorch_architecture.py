"""
Native PyTorch restoration architecture for Windows + RTX 5060 Ti.

Key migration choices:
- Full execution path is PyTorch-first.
- The privileged dictionary operates at the 64x64 bottleneck, not at 512x512.
- Fourier Fully Connected blocks are implemented as native torch modules.
- The model accepts masked RGB plus a binary damage mask and returns a restored RGB image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            activation if activation is not None else nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseConvGNAct(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvGNAct(channels, channels, 3)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return F.gelu(x + residual)


class FourierUnit(nn.Module):
    """
    Native torch Fourier unit with learned frequency mixing.

    This follows the standard LaMa-style pattern:
    spatial tensor -> FFT -> real/imag mixing -> inverse FFT.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels * 2), out_channels * 2),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # shape: (B, C, H, W)
        _, _, height, width = x.shape
        input_dtype = x.dtype
        # Force FFT math to float32 for BF16 stability, then cast back.
        x_fft = x.float()  # shape: (B, C, H, W)
        spectrum = torch.fft.rfft2(x_fft, norm="ortho")  # shape: (B, C, H, W_fft)
        spectrum = torch.cat([spectrum.real, spectrum.imag], dim=1)  # shape: (B, 2C, H, W_fft)
        spectrum = self.mix(spectrum).float()  # shape: (B, 2C_out, H, W_fft)
        real, imag = torch.chunk(spectrum, 2, dim=1)  # shape: (B, C_out, H, W_fft) each
        spectrum = torch.complex(real.float(), imag.float())  # shape: (B, C_out, H, W_fft)
        output = torch.fft.irfft2(spectrum, s=(height, width), norm="ortho")  # shape: (B, C_out, H, W)
        return output.to(dtype=input_dtype)


class SpectralTransform(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pre = ConvGNAct(channels, channels, kernel_size=1)
        self.fourier = FourierUnit(channels, channels)
        self.post = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        x = self.fourier(x)
        return self.post(x)


class FFCBlock(nn.Module):
    """
    Local/global feature routing with cross-branch exchange.

    This keeps the spirit of FFC blocks while remaining practical for
    512x512 mural crops on a Windows desktop GPU.
    """

    def __init__(self, channels: int, global_ratio: float = 0.5) -> None:
        super().__init__()
        global_channels = max(1, int(round(channels * global_ratio)))
        local_channels = channels - global_channels
        if local_channels <= 0:
            raise ValueError("FFCBlock requires at least one local channel.")

        self.local_channels = local_channels
        self.global_channels = global_channels

        self.local_to_local = ConvGNAct(local_channels, local_channels, 3)
        self.local_to_global = ConvGNAct(local_channels, global_channels, 3)
        self.global_to_local = ConvGNAct(global_channels, local_channels, 3)
        self.global_to_global = SpectralTransform(global_channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_local, x_global = torch.split(x, [self.local_channels, self.global_channels], dim=1)
        out_local = self.local_to_local(x_local) + self.global_to_local(x_global)
        out_global = self.global_to_global(x_global) + self.local_to_global(x_local)
        out = torch.cat([out_local, out_global], dim=1)
        return self.fuse(out) + x


class DecoderFusionBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            ResidualConvBlock(out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([x, skip], dim=1))


class UpsampleConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(in_channels, out_channels, 3),
            ResidualConvBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _downsample_validity_map(mask: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    validity = 1.0 - mask
    if validity.shape[-2:] == target_hw:
        return validity
    return F.interpolate(validity, size=target_hw, mode="bilinear", align_corners=False)


def _propagate_valid_colors(
    image: torch.Tensor,
    validity: torch.Tensor,
    kernel_sizes: Tuple[int, ...] = (5, 11, 21, 41),
    smooth_iterations: int = 8,
    smooth_kernel_sizes: Tuple[int, ...] = (3, 5),
) -> torch.Tensor:
    # shape: image=(B, 3, H, W), validity=(B, 1, H, W)
    # Build the anchor with classical CV inpainting rather than shell-style
    # masked averaging. The old diffusion anchor created concentric support
    # contours inside medium compact holes, which the residual decoder then
    # amplified into visible rings.
    del kernel_sizes, smooth_iterations, smooth_kernel_sizes

    known = validity.clamp(0.0, 1.0)  # shape: (B, 1, H, W)
    unknown = (1.0 - known).clamp(0.0, 1.0)  # shape: (B, 1, H, W)
    if not bool(unknown.any()):
        return image.clamp(0.0, 1.0)

    image_cpu = image.detach().float().clamp(0.0, 1.0).cpu()  # shape: (B, 3, H, W)
    known_cpu = known.detach().float().cpu()  # shape: (B, 1, H, W)
    anchors = []
    for sample_image, sample_known in zip(image_cpu, known_cpu):
        # shape: sample_image=(3, H, W), sample_known=(1, H, W)
        known_mask = (sample_known[0].numpy() > 0.5).astype(np.uint8)  # shape: (H, W)
        hole_mask = (1 - known_mask).astype(np.uint8)  # shape: (H, W)
        if int(hole_mask.sum()) == 0:
            anchors.append(sample_image)
            continue

        rgb_uint8 = (sample_image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)  # shape: (H, W, 3)
        bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)  # shape: (H, W, 3)
        inpaint_mask = (hole_mask * 255).astype(np.uint8)  # shape: (H, W)
        inpaint_radius = float(max(3, min(rgb_uint8.shape[0], rgb_uint8.shape[1]) // 96))
        inpainted_bgr = cv2.inpaint(
            bgr_uint8,
            inpaint_mask,
            inpaint_radius,
            cv2.INPAINT_TELEA,
        )  # shape: (H, W, 3)
        inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)  # shape: (H, W, 3)
        anchor = torch.from_numpy(inpainted_rgb).permute(2, 0, 1).float() / 255.0  # shape: (3, H, W)
        # Preserve known mural pixels exactly; only fill where validity says they
        # are unavailable.
        anchor = (sample_image * sample_known) + (anchor * (1.0 - sample_known))
        anchors.append(anchor)

    return torch.stack(anchors, dim=0).to(device=image.device, dtype=image.dtype).clamp(0.0, 1.0)


def _fixed_gaussian_blur(image: torch.Tensor, kernel_size: int = 21, sigma: float = 5.0) -> torch.Tensor:
    # Keep the anchor as a low-frequency color/illumination cue.  Running the
    # blur in float32 avoids BF16 convolution edge cases on Windows.
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    coords = torch.arange(kernel_size, device=image.device, dtype=torch.float32)
    coords = coords - float(kernel_size - 1) / 2.0
    kernel_1d = torch.exp(-(coords.square()) / (2.0 * float(sigma) ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-8)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(image.shape[1], 1, 1, 1)
    pad = kernel_size // 2
    padded = F.pad(image.float(), (pad, pad, pad, pad), mode="reflect")
    blurred = F.conv2d(padded, kernel, groups=image.shape[1])
    return blurred.to(dtype=image.dtype).clamp(0.0, 1.0)


class DamageAwareFrontEnd(nn.Module):
    def __init__(self, base_channels: int, bottleneck_channels: int) -> None:
        super().__init__()
        self.mask_embed = nn.Sequential(
            ConvGNAct(1, base_channels // 2, kernel_size=3),
            nn.Conv2d(base_channels // 2, base_channels, kernel_size=1, bias=False),
        )
        self.image_gate = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.validity_head = nn.Sequential(
            ConvGNAct(base_channels, base_channels, kernel_size=3),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.context_refine = nn.Sequential(
            ConvGNAct(base_channels, base_channels, kernel_size=3),
            ResidualConvBlock(base_channels),
        )
        self.bottleneck_validity_proj = nn.Sequential(
            nn.Conv2d(1, bottleneck_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(bottleneck_channels), bottleneck_channels),
        )

    def forward(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        visible_image = masked_image * (1.0 - mask)  # shape: (B, 3, H, W)
        mask_features = self.mask_embed(mask)  # shape: (B, C, H, W)
        image_gate = self.image_gate(visible_image)  # shape: (B, C, H, W)
        fused = mask_features + image_gate * mask_features  # shape: (B, C, H, W)
        fused = self.context_refine(fused)  # shape: (B, C, H, W)
        learned_damage = self.validity_head(fused)  # shape: (B, 1, H, W)
        # Existing checkpoints learned this head closer to "damage likelihood" than
        # "visible-content validity", so invert it before using it for routing.
        learned_validity = 1.0 - learned_damage  # shape: (B, 1, H, W)
        explicit_validity = 1.0 - mask  # shape: (B, 1, H, W)
        validity_map = torch.clamp(0.5 * learned_validity + 0.5 * explicit_validity, 0.0, 1.0)  # shape: (B, 1, H, W)
        bottleneck_validity = self.bottleneck_validity_proj(
            _downsample_validity_map(mask, (masked_image.shape[-2] // 8, masked_image.shape[-1] // 8))
        )  # shape: (B, C_bottleneck, H/8, W/8)
        return fused, validity_map, learned_validity, bottleneck_validity


class MaskAwareAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8, use_mask_aware: bool = True) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("MaskAwareAttention requires channels to be divisible by num_heads.")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_mask_aware = use_mask_aware
        self.q_proj = nn.Linear(channels, channels, bias=False)
        self.k_proj = nn.Linear(channels, channels, bias=False)
        self.v_proj = nn.Linear(channels, channels, bias=False)
        self.out_proj = nn.Linear(channels, channels, bias=False)
        self.validity_bias = nn.Linear(1, channels)

    def forward(self, tokens: torch.Tensor, validity_tokens: torch.Tensor) -> torch.Tensor:
        # shape: tokens=(B, N, C), validity_tokens=(B, N, 1)
        batch, num_tokens, _ = tokens.shape
        validity_tokens = validity_tokens.clamp(0.0, 1.0)  # shape: (B, N, 1)
        if not self.use_mask_aware:
            q = self.q_proj(tokens)  # shape: (B, N, C)
            k = self.k_proj(tokens)  # shape: (B, N, C)
            v = self.v_proj(tokens)  # shape: (B, N, C)

            q = q.view(batch, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # shape: (B, H, N, D)
            k = k.view(batch, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # shape: (B, H, N, D)
            v = v.view(batch, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # shape: (B, H, N, D)
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # shape: (B, H, N, N)
            attn = attn.softmax(dim=-1)  # shape: (B, H, N, N)
            attended = torch.matmul(attn, v)  # shape: (B, H, N, D)
            attended = attended.transpose(1, 2).contiguous().view(batch, num_tokens, self.channels)  # shape: (B, N, C)
            return self.out_proj(attended)  # shape: (B, N, C)

        conditioned_tokens = tokens + self.validity_bias(validity_tokens)  # shape: (B, N, C)

        q = self.q_proj(conditioned_tokens)  # shape: (B, N, C)
        k = self.k_proj(conditioned_tokens)  # shape: (B, N, C)
        v = self.v_proj(tokens)  # shape: (B, N, C)

        q = q.view(batch, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # shape: (B, H, N, D)
        k = k.view(batch, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # shape: (B, H, N, D)
        v = v.view(batch, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # shape: (B, H, N, D)

        key_validity = validity_tokens.view(batch, 1, 1, num_tokens)  # shape: (B, 1, 1, N)
        value_validity = validity_tokens.view(batch, 1, num_tokens, 1)  # shape: (B, 1, N, 1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # shape: (B, H, N, N)
        attn = attn.masked_fill(key_validity < 1e-3, torch.finfo(attn.dtype).min)  # shape: (B, H, N, N)
        attn = attn.softmax(dim=-1)  # shape: (B, H, N, N)
        attn = attn * key_validity  # shape: (B, H, N, N)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # shape: (B, H, N, N)
        v = v * value_validity  # shape: (B, H, N, D)

        attended = torch.matmul(attn, v)  # shape: (B, H, N, D)
        attended = attended.transpose(1, 2).contiguous().view(batch, num_tokens, self.channels)  # shape: (B, N, C)
        attended = self.out_proj(attended)  # shape: (B, N, C)
        return attended * validity_tokens  # shape: (B, N, C)


class MaskAwareTransformerBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        use_mask_aware: bool = True,
    ) -> None:
        super().__init__()
        self.position = DepthwiseConvGNAct(channels, kernel_size=3)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MaskAwareAttention(channels, num_heads=num_heads, use_mask_aware=use_mask_aware)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * mlp_ratio),
            nn.GELU(),
            nn.Linear(channels * mlp_ratio, channels),
        )

    def forward(self, x: torch.Tensor, validity: torch.Tensor) -> torch.Tensor:
        # shape: x=(B, C, H, W), validity=(B, 1, H, W)
        batch, channels, height, width = x.shape
        x = x + self.position(x)  # shape: (B, C, H, W)
        tokens = x.flatten(2).transpose(1, 2)  # shape: (B, N, C)
        validity_tokens = validity.flatten(2).transpose(1, 2).clamp(0.0, 1.0)  # shape: (B, N, 1)

        attn_delta = self.attn(self.norm1(tokens), validity_tokens)  # shape: (B, N, C)
        tokens = tokens + attn_delta  # shape: (B, N, C)
        mlp_delta = self.mlp(self.norm2(tokens)) * validity_tokens  # shape: (B, N, C)
        tokens = tokens + mlp_delta  # shape: (B, N, C)

        x = tokens.transpose(1, 2).reshape(batch, channels, height, width)  # shape: (B, C, H, W)
        return x


class TransformerStructureRestorer(nn.Module):
    def __init__(
        self,
        channels: int,
        depth: int,
        num_heads: int,
        mlp_ratio: int = 4,
        use_mask_aware: bool = True,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                MaskAwareTransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_mask_aware=use_mask_aware,
                )
                for _ in range(depth)
            ]
        )
        self.structure_refine = nn.Sequential(
            ResidualConvBlock(channels),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )

    def forward(self, x: torch.Tensor, validity_features: torch.Tensor, validity_map: torch.Tensor) -> torch.Tensor:
        # shape: x=(B, C, H, W), validity_features=(B, C, H, W), validity_map=(B, 1, H_full, W_full)
        x = self.input_proj(torch.cat([x, validity_features], dim=1))  # shape: (B, C, H, W)
        structure_validity = F.interpolate(validity_map, size=x.shape[-2:], mode="bilinear", align_corners=False)  # shape: (B, 1, H, W)
        for block in self.blocks:
            x = block(x, structure_validity)  # shape: (B, C, H, W)
        return x + self.structure_refine(x)  # shape: (B, C, H, W)


class PrivilegedDictionary2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        atom_dim: int = 256,
        num_atoms: int = 512,
        top_k: int = 4,
        ema_decay: float = 0.995,
    ) -> None:
        super().__init__()
        self.atom_dim = atom_dim
        self.num_atoms = num_atoms
        self.top_k = min(top_k, num_atoms)
        self.ema_decay = ema_decay

        self.query_proj = nn.Conv2d(in_channels, atom_dim, kernel_size=1, bias=False)
        self.value_proj = nn.Conv2d(in_channels, atom_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(atom_dim, in_channels, kernel_size=1, bias=False)
        self.validity_gate = nn.Sequential(
            nn.Conv2d(atom_dim + 1, atom_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(atom_dim), atom_dim),
            nn.GELU(),
            nn.Conv2d(atom_dim, atom_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.register_buffer("atoms", F.normalize(torch.randn(num_atoms, atom_dim), dim=-1))

    def forward(self, x: torch.Tensor, validity_map: torch.Tensor) -> torch.Tensor:
        # shape: x=(B, C, H, W), validity_map=(B, 1, H, W)
        batch, _, height, width = x.shape
        validity_map = validity_map.clamp(0.0, 1.0)  # shape: (B, 1, H, W)
        validity_tokens = validity_map.flatten(2).transpose(1, 2)  # shape: (B, N, 1)
        queries = self.query_proj(x).flatten(2).transpose(1, 2)  # shape: (B, N, D)
        queries = F.normalize(queries, dim=-1, eps=1e-6)  # shape: (B, N, D)
        values = self.value_proj(x)  # shape: (B, D, H, W)

        atoms = F.normalize(self.atoms, dim=-1, eps=1e-6)  # shape: (K, D)
        similarity = queries @ atoms.t()  # shape: (B, N, K)
        weights, indices = similarity.topk(k=self.top_k, dim=-1)  # shape: (B, N, top_k)
        weights = weights.softmax(dim=-1)  # shape: (B, N, top_k)
        selected = atoms[indices]  # shape: (B, N, top_k, D)
        prior = (selected * weights.unsqueeze(-1)).sum(dim=-2)  # shape: (B, N, D)
        prior = prior.transpose(1, 2).reshape(batch, self.atom_dim, height, width)  # shape: (B, D, H, W)
        gate_input = torch.cat([prior, validity_map], dim=1)  # shape: (B, D + 1, H, W)
        gate = self.validity_gate(gate_input) * (1.0 - validity_map)  # shape: (B, D, H, W)
        prior = gate * prior + (1.0 - gate) * values  # shape: (B, D, H, W)

        if self.training:
            self._ema_update(queries.detach(), indices[..., 0].detach(), validity_tokens.detach())

        return self.out_proj(prior)  # shape: (B, C, H, W)

    @torch.no_grad()
    def _ema_update(self, queries: torch.Tensor, best_indices: torch.Tensor, validity_tokens: torch.Tensor) -> None:
        flat_queries = queries.reshape(-1, self.atom_dim)
        flat_indices = best_indices.reshape(-1)
        flat_validity = validity_tokens.reshape(-1)
        keep = flat_validity > 1e-3
        if not keep.any():
            return
        flat_queries = flat_queries[keep]
        flat_indices = flat_indices[keep]
        counts = torch.bincount(flat_indices, minlength=self.num_atoms).to(flat_queries.dtype)
        sums = flat_queries.new_zeros(self.num_atoms, self.atom_dim)
        sums.index_add_(0, flat_indices, flat_queries)
        valid = counts > 0
        if valid.any():
            means = sums[valid] / counts[valid].unsqueeze(-1)
            updated = self.atoms[valid] * self.ema_decay + means * (1.0 - self.ema_decay)
            self.atoms[valid] = F.normalize(updated, dim=-1)


class SymmetryGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mirror_proj = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 4 + 2, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            ResidualConvBlock(channels),
        )

    def fuse_branches(
        self,
        local_context: torch.Tensor,
        mirrored_branch: torch.Tensor,
        dictionary_branch: torch.Tensor,
    ) -> torch.Tensor:
        # shape: local_context=(B, C, H, W), mirrored_branch=(B, C, H, W), dictionary_branch=(B, C, H, W)
        # Return a residual context delta rather than a second copy of local structure.
        fused_context = self.fusion_proj(torch.cat([local_context, mirrored_branch, dictionary_branch], dim=1))  # shape: (B, C, H, W)
        return fused_context - local_context  # shape: (B, C, H, W)

    def forward(
        self,
        x: torch.Tensor,
        dictionary_prior: torch.Tensor,
        validity_map: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # shape: x=(B, C, H, W), dictionary_prior=(B, C, H, W), validity_map=(B, 1, H, W)
        validity_map = validity_map.clamp(0.0, 1.0)  # shape: (B, 1, H, W)
        flipped = torch.flip(x, dims=[3])  # shape: (B, C, H, W)
        mirrored_validity = torch.flip(validity_map, dims=[3]).clamp(0.0, 1.0)  # shape: (B, 1, H, W)
        mirrored_source = flipped * mirrored_validity  # shape: (B, C, H, W)
        mirrored_context = self.mirror_proj(torch.cat([x, mirrored_source, mirrored_validity], dim=1))  # shape: (B, C, H, W)
        gate_features = torch.cat(
            [
                x,
                mirrored_context,
                dictionary_prior,
                (x - flipped).abs(),
                validity_map,
                mirrored_validity,
            ],
            dim=1,
        )  # shape: (B, 4C + 2, H, W)
        raw_gate = self.gate(gate_features)  # shape: (B, 1, H, W)
        # Damp symmetry trust in uncertain / masked target regions so the model falls back
        # to learned priors and local structure instead of painting mirrored color bands.
        target_symmetry_allowance = 0.2 + (0.8 * validity_map)  # shape: (B, 1, H, W)
        gate = raw_gate * mirrored_validity * target_symmetry_allowance  # shape: (B, 1, H, W)
        local_context = x  # shape: (B, C, H, W)
        mirrored_branch = gate * mirrored_context  # shape: (B, C, H, W)
        dictionary_branch = (1.0 - gate) * dictionary_prior  # shape: (B, C, H, W)
        context_delta = self.fuse_branches(local_context, mirrored_branch, dictionary_branch)  # shape: (B, C, H, W)
        return context_delta, gate, mirrored_context, mirrored_branch, dictionary_branch


class Encoder(nn.Module):
    def __init__(self, base_channels: int = 64, bottleneck_channels: int = 256) -> None:
        super().__init__()
        self.front_end = DamageAwareFrontEnd(base_channels=base_channels, bottleneck_channels=bottleneck_channels)
        self.stem = nn.Sequential(
            ConvGNAct(4, base_channels, 7),
            ResidualConvBlock(base_channels),
        )
        self.validity_stem = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(base_channels), base_channels),
        )
        self.down1 = nn.Sequential(
            ConvGNAct(base_channels, base_channels * 2, 3, stride=2),
            ResidualConvBlock(base_channels * 2),
        )
        self.validity_down1 = nn.Sequential(
            nn.Conv2d(1, base_channels * 2, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(base_channels * 2), base_channels * 2),
        )
        self.down2 = nn.Sequential(
            ConvGNAct(base_channels * 2, base_channels * 4, 3, stride=2),
            ResidualConvBlock(base_channels * 4),
        )
        self.validity_down2 = nn.Sequential(
            nn.Conv2d(1, base_channels * 4, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(base_channels * 4), base_channels * 4),
        )
        self.down3 = nn.Sequential(
            ConvGNAct(base_channels * 4, bottleneck_channels, 3, stride=2),
            ResidualConvBlock(bottleneck_channels),
        )
        self.validity_down3 = nn.Sequential(
            nn.Conv2d(1, bottleneck_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(bottleneck_channels), bottleneck_channels),
        )

    def forward(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        front_features, validity_map, learned_validity_map, bottleneck_validity = self.front_end(masked_image, mask)
        x = torch.cat([masked_image, mask], dim=1)  # shape: (B, 4, H, W)
        validity0 = _downsample_validity_map(mask, masked_image.shape[-2:])  # shape: (B, 1, H, W)
        skip0 = self.stem(x) + front_features + self.validity_stem(validity0)  # shape: (B, C, H, W)
        validity1 = _downsample_validity_map(mask, (masked_image.shape[-2] // 2, masked_image.shape[-1] // 2))  # shape: (B, 1, H/2, W/2)
        skip1 = self.down1(skip0) + self.validity_down1(validity1)  # shape: (B, 2C, H/2, W/2)
        validity2 = _downsample_validity_map(mask, (masked_image.shape[-2] // 4, masked_image.shape[-1] // 4))  # shape: (B, 1, H/4, W/4)
        skip2 = self.down2(skip1) + self.validity_down2(validity2)  # shape: (B, 4C, H/4, W/4)
        bottleneck_input_validity = _downsample_validity_map(mask, bottleneck_validity.shape[-2:])  # shape: (B, 1, H/8, W/8)
        bottleneck = self.down3(skip2) + self.validity_down3(bottleneck_input_validity)  # shape: (B, C_bottleneck, H/8, W/8)
        return (
            skip0,
            skip1,
            skip2,
            bottleneck,
            validity_map,
            learned_validity_map,
            bottleneck_validity,
            validity0,
            validity1,
            validity2,
        )


class Decoder(nn.Module):
    def __init__(self, base_channels: int = 64, bottleneck_channels: int = 256, ffc_blocks: int = 6) -> None:
        super().__init__()
        self.conditioning_proj = nn.Sequential(
            nn.Conv2d((bottleneck_channels * 3) + 2, bottleneck_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(bottleneck_channels), bottleneck_channels),
            nn.GELU(),
            nn.Conv2d(bottleneck_channels, bottleneck_channels, kernel_size=3, padding=1),
        )
        self.structure_proj = nn.Sequential(
            nn.Conv2d(bottleneck_channels * 2, bottleneck_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(bottleneck_channels), bottleneck_channels),
            nn.GELU(),
            ResidualConvBlock(bottleneck_channels),
        )
        nn.init.zeros_(self.conditioning_proj[-1].weight)
        nn.init.zeros_(self.conditioning_proj[-1].bias)
        self.ffc = nn.Sequential(*[FFCBlock(bottleneck_channels, global_ratio=0.5) for _ in range(ffc_blocks)])
        self.up1 = UpsampleConvBlock(bottleneck_channels, base_channels * 4)
        self.fuse1 = DecoderFusionBlock(base_channels * 4, base_channels * 4, base_channels * 4)
        self.up2 = UpsampleConvBlock(base_channels * 4, base_channels * 2)
        self.fuse2 = DecoderFusionBlock(base_channels * 2, base_channels * 2, base_channels * 2)
        self.up3 = UpsampleConvBlock(base_channels * 2, base_channels)
        self.fuse3 = DecoderFusionBlock(base_channels, base_channels, base_channels)
        self.refine = nn.Sequential(
            ConvGNAct(base_channels, base_channels, 3),
            ResidualConvBlock(base_channels),
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1),
        )

    def _gate_skip(self, skip: torch.Tensor, validity: torch.Tensor, floor: float = 0.15) -> torch.Tensor:
        resized_validity = F.interpolate(validity, size=skip.shape[-2:], mode="bilinear", align_corners=False)  # shape: (B, 1, H, W)
        return skip * (floor + (1.0 - floor) * resized_validity)  # shape: (B, C, H, W)

    def forward(
        self,
        structure_bottleneck: torch.Tensor,
        dictionary_delta: torch.Tensor,
        mirrored_delta: torch.Tensor,
        context_delta: torch.Tensor,
        symmetry_gate: torch.Tensor,
        bottleneck_validity: torch.Tensor,
        skip2: torch.Tensor,
        skip1: torch.Tensor,
        skip0: torch.Tensor,
        skip2_validity: torch.Tensor,
        skip1_validity: torch.Tensor,
        skip0_validity: torch.Tensor,
    ) -> torch.Tensor:
        # Explicitly project local structure together with non-local prior cues so
        # the decoder can learn branch-specific behavior instead of collapsing to
        # a local-only shortcut.
        conditioning_features = torch.cat(
            [
                structure_bottleneck,
                1.2 * dictionary_delta,
                0.5 * mirrored_delta,
                symmetry_gate,
                bottleneck_validity,
            ],
            dim=1,
        )  # shape: (B, 3C + 2, H/8, W/8)
        conditioned_context = self.conditioning_proj(conditioning_features)  # shape: (B, C_bottleneck, H/8, W/8)
        # Keep the learned local bottleneck path intact, then add the explicit non-local
        # conditioning afterward so prior/mirrored cues cannot be washed out immediately.
        # The symmetry gate already computes a fused bottleneck context delta; inject it
        # directly here so the decoder actually consumes the routed non-local signal.
        local_only_context = torch.zeros_like(conditioned_context)  # shape: (B, C_bottleneck, H/8, W/8)
        x = self.structure_proj(torch.cat([structure_bottleneck, local_only_context], dim=1))  # shape: (B, C_bottleneck, H/8, W/8)
        x = x + conditioned_context + context_delta  # shape: (B, C_bottleneck, H/8, W/8)
        x = self.ffc(x)  # shape: (B, C_bottleneck, H/8, W/8)
        x = self.up1(x)  # shape: (B, 4C, H/4, W/4)
        x = self.fuse1(x, self._gate_skip(skip2, skip2_validity))  # shape: (B, 4C, H/4, W/4)
        x = self.up2(x)  # shape: (B, 2C, H/2, W/2)
        x = self.fuse2(x, self._gate_skip(skip1, skip1_validity))  # shape: (B, 2C, H/2, W/2)
        x = self.up3(x)  # shape: (B, C, H, W)
        x = self.fuse3(x, self._gate_skip(skip0, skip0_validity))  # shape: (B, C, H, W)
        return self.refine(x)  # shape: (B, 3, H, W)


class LightweightPatchGAN(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


@dataclass
class ArchConfig:
    input_size: int = 512
    base_channels: int = 64
    bottleneck_channels: int = 256
    dictionary_atoms: int = 512
    dictionary_dim: int = 256
    dictionary_top_k: int = 4
    transformer_depth: int = 4
    transformer_heads: int = 8
    ffc_blocks: int = 6
    use_base_color_anchor: bool = True
    use_privileged_dictionary: bool = True
    use_symmetry_gate: bool = True
    use_mask_aware_attention: bool = True


class RestorationArch(nn.Module):
    def __init__(self, config: ArchConfig | None = None) -> None:
        super().__init__()
        self.config = config or ArchConfig()
        self.branch_dropout_prob = 0.0
        self.encoder = Encoder(
            base_channels=self.config.base_channels,
            bottleneck_channels=self.config.bottleneck_channels,
        )
        self.bottleneck_blocks = TransformerStructureRestorer(
            channels=self.config.bottleneck_channels,
            depth=self.config.transformer_depth,
            num_heads=self.config.transformer_heads,
            use_mask_aware=self.config.use_mask_aware_attention,
        )
        self.dictionary = PrivilegedDictionary2D(
            in_channels=self.config.bottleneck_channels,
            atom_dim=self.config.dictionary_dim,
            num_atoms=self.config.dictionary_atoms,
            top_k=self.config.dictionary_top_k,
        )
        self.symmetry_gate = SymmetryGate(self.config.bottleneck_channels)
        self.decoder = Decoder(
            base_channels=self.config.base_channels,
            bottleneck_channels=self.config.bottleneck_channels,
            ffc_blocks=self.config.ffc_blocks,
        )
    def _compose_prediction(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor,
        base_color_anchor: torch.Tensor,
        logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # shape: masked_image=(B, 3, H, W), mask=(B, 1, H, W), base_color_anchor=(B, 3, H, W), logits=(B, 3, H, W)
        if self.config.use_base_color_anchor:
            residual = 0.35 * torch.tanh(logits)  # shape: (B, 3, H, W)
            hole_prediction = (base_color_anchor + residual).clamp(0.0, 1.0)  # shape: (B, 3, H, W)
        else:
            hole_prediction = torch.sigmoid(logits)  # shape: (B, 3, H, W)
        blurred_anchor = _fixed_gaussian_blur(base_color_anchor, kernel_size=21, sigma=5.0)
        anchor_confidence = torch.zeros_like(mask)
        restored = masked_image * (1.0 - mask) + (hole_prediction * mask)  # shape: (B, 3, H, W)
        return hole_prediction, restored, anchor_confidence, blurred_anchor

    def _decode_prediction(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor,
        base_color_anchor: torch.Tensor,
        structure_bottleneck: torch.Tensor,
        dictionary_delta: torch.Tensor,
        mirrored_delta: torch.Tensor,
        context_delta: torch.Tensor,
        symmetry_gate: torch.Tensor,
        bottleneck_validity: torch.Tensor,
        skip2: torch.Tensor,
        skip1: torch.Tensor,
        skip0: torch.Tensor,
        validity2: torch.Tensor,
        validity1: torch.Tensor,
        validity0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.decoder(
            structure_bottleneck,
            dictionary_delta,
            mirrored_delta,
            context_delta,
            symmetry_gate,
            bottleneck_validity,
            skip2,
            skip1,
            skip0,
            validity2,
            validity1,
            validity0,
        )  # shape: (B, 3, H, W)
        hole_prediction, restored, _, _ = self._compose_prediction(
            masked_image,
            mask,
            base_color_anchor,
            logits,
        )
        return hole_prediction, restored

    def _apply_branch_dropout(
        self,
        structure_bottleneck: torch.Tensor,
        prior: torch.Tensor,
        mirrored_context: torch.Tensor,
        prior_delta: torch.Tensor,
        mirrored_delta: torch.Tensor,
        context_delta: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        branch_dropout_prob = float(self.branch_dropout_prob)
        if (not self.training) or branch_dropout_prob <= 0.0:
            return prior_delta, mirrored_delta, context_delta, gate

        choice = torch.rand(
            (structure_bottleneck.shape[0], 1, 1, 1),
            device=structure_bottleneck.device,
            dtype=structure_bottleneck.dtype,
        )  # shape: (B, 1, 1, 1)
        use_prior_only = choice < (0.5 * branch_dropout_prob)  # shape: (B, 1, 1, 1)
        use_mirror_only = (choice >= (0.5 * branch_dropout_prob)) & (choice < branch_dropout_prob)  # shape: (B, 1, 1, 1)
        if not (bool(use_prior_only.any()) or bool(use_mirror_only.any())):
            return prior_delta, mirrored_delta, context_delta, gate

        zero_delta = torch.zeros_like(prior_delta)  # shape: (B, C, H, W)
        zero_gate = torch.zeros_like(gate)  # shape: (B, 1, H, W)
        local_prior_context_delta = self.symmetry_gate.fuse_branches(
            structure_bottleneck,
            torch.zeros_like(mirrored_context),
            prior,
        )  # shape: (B, C, H, W)
        local_mirrored_context_delta = self.symmetry_gate.fuse_branches(
            structure_bottleneck,
            mirrored_context,
            torch.zeros_like(prior),
        )  # shape: (B, C, H, W)

        prior_delta = torch.where(use_mirror_only.expand_as(prior_delta), zero_delta, prior_delta)  # shape: (B, C, H, W)
        mirrored_delta = torch.where(use_prior_only.expand_as(mirrored_delta), zero_delta, mirrored_delta)  # shape: (B, C, H, W)
        context_delta = torch.where(use_prior_only.expand_as(context_delta), local_prior_context_delta, context_delta)  # shape: (B, C, H, W)
        context_delta = torch.where(use_mirror_only.expand_as(context_delta), local_mirrored_context_delta, context_delta)  # shape: (B, C, H, W)
        gate = torch.where(use_prior_only.expand_as(gate), zero_gate, gate)  # shape: (B, 1, H, W)
        return prior_delta, mirrored_delta, context_delta, gate

    def forward(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor,
        return_debug_ablations: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # shape: masked_image=(B, 3, H, W), mask=(B, 1, H, W)
        (
            skip0,
            skip1,
            skip2,
            bottleneck,
            validity_map,
            learned_validity_map,
            bottleneck_validity,
            validity0,
            validity1,
            validity2,
        ) = self.encoder(
            masked_image,
            mask,
        )
        structure_bottleneck = self.bottleneck_blocks(bottleneck, bottleneck_validity, validity_map)  # shape: (B, C_bottleneck, H/8, W/8)
        base_color_anchor = _propagate_valid_colors(masked_image, 1.0 - mask)  # shape: (B, 3, H, W)
        bottleneck_mask_validity = F.interpolate(
            validity_map,
            size=structure_bottleneck.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )  # shape: (B, 1, H/8, W/8)
        if self.config.use_privileged_dictionary:
            prior = self.dictionary(structure_bottleneck, bottleneck_mask_validity)  # shape: (B, C_bottleneck, H/8, W/8)
            prior_delta = prior - structure_bottleneck  # shape: (B, C_bottleneck, H/8, W/8)
        else:
            prior = torch.zeros_like(structure_bottleneck)  # shape: (B, C_bottleneck, H/8, W/8)
            prior_delta = torch.zeros_like(structure_bottleneck)  # shape: (B, C_bottleneck, H/8, W/8)

        if self.config.use_symmetry_gate:
            context_delta, gate, mirrored_context, mirrored_branch, dictionary_branch = self.symmetry_gate(
                structure_bottleneck,
                prior,
                bottleneck_mask_validity,
            )
            mirrored_delta = mirrored_context - structure_bottleneck  # shape: (B, C_bottleneck, H/8, W/8)
        else:
            gate = torch.zeros_like(bottleneck_mask_validity)  # shape: (B, 1, H/8, W/8)
            mirrored_context = torch.zeros_like(structure_bottleneck)  # shape: (B, C_bottleneck, H/8, W/8)
            mirrored_branch = torch.zeros_like(structure_bottleneck)  # shape: (B, C_bottleneck, H/8, W/8)
            dictionary_branch = prior  # shape: (B, C_bottleneck, H/8, W/8)
            mirrored_delta = torch.zeros_like(structure_bottleneck)  # shape: (B, C_bottleneck, H/8, W/8)
            if self.config.use_privileged_dictionary:
                context_delta = self.symmetry_gate.fuse_branches(
                    structure_bottleneck,
                    mirrored_branch,
                    dictionary_branch,
                )  # shape: (B, C_bottleneck, H/8, W/8)
            else:
                context_delta = torch.zeros_like(structure_bottleneck)  # shape: (B, C_bottleneck, H/8, W/8)

        prior_delta, mirrored_delta, context_delta, gate = self._apply_branch_dropout(
            structure_bottleneck,
            prior,
            mirrored_context,
            prior_delta,
            mirrored_delta,
            context_delta,
            gate,
        )
        logits = self.decoder(
            structure_bottleneck,
            prior_delta,
            mirrored_delta,
            context_delta,
            gate,
            bottleneck_mask_validity,
            skip2,
            skip1,
            skip0,
            validity2,
            validity1,
            validity0,
        )
        hole_prediction, restored, anchor_confidence, blurred_base_color_anchor = self._compose_prediction(
            masked_image,
            mask,
            base_color_anchor,
            logits,
        )
        outputs = {
            "restored": restored,
            "hole_prediction": hole_prediction,
            "base_color_anchor": base_color_anchor,
            "blurred_base_color_anchor": blurred_base_color_anchor,
            "anchor_confidence": anchor_confidence,
            "bottleneck": structure_bottleneck,
            "prior": prior,
            "prior_delta": prior_delta,
            "context_delta": context_delta,
            "symmetry_gate": gate,
            "mirrored_context": mirrored_context,
            "mirrored_delta": mirrored_delta,
            "mirrored_branch": mirrored_branch,
            "dictionary_branch": dictionary_branch,
            "validity_map": validity_map,
            "learned_validity_map": learned_validity_map,
        }
        if return_debug_ablations:
            zero_delta = torch.zeros_like(structure_bottleneck)  # shape: (B, C, H/8, W/8)
            zero_context_delta = torch.zeros_like(context_delta)  # shape: (B, C, H/8, W/8)
            zero_gate = torch.zeros_like(gate)  # shape: (B, 1, H/8, W/8)
            local_prior_context_delta = self.symmetry_gate.fuse_branches(
                structure_bottleneck,
                torch.zeros_like(mirrored_context),
                prior,
            )  # shape: (B, C, H/8, W/8)
            local_mirrored_context_delta = self.symmetry_gate.fuse_branches(
                structure_bottleneck,
                mirrored_context,
                torch.zeros_like(prior),
            )  # shape: (B, C, H/8, W/8)

            local_only_prediction, local_only_restored = self._decode_prediction(
                masked_image,
                mask,
                base_color_anchor,
                structure_bottleneck,
                zero_delta,
                zero_delta,
                zero_context_delta,
                zero_gate,
                bottleneck_mask_validity,
                skip2,
                skip1,
                skip0,
                validity2,
                validity1,
                validity0,
            )
            outputs.update(
                {
                    "ablation_local_only": local_only_restored,
                    "ablation_local_only_hole_prediction": local_only_prediction,
                }
            )
            local_prior_prediction, local_prior_restored = self._decode_prediction(
                masked_image,
                mask,
                base_color_anchor,
                structure_bottleneck,
                prior_delta,
                zero_delta,
                local_prior_context_delta,
                zero_gate,
                bottleneck_mask_validity,
                skip2,
                skip1,
                skip0,
                validity2,
                validity1,
                validity0,
            )
            local_mirrored_prediction, local_mirrored_restored = self._decode_prediction(
                masked_image,
                mask,
                base_color_anchor,
                structure_bottleneck,
                zero_delta,
                mirrored_delta,
                local_mirrored_context_delta,
                gate,
                bottleneck_mask_validity,
                skip2,
                skip1,
                skip0,
                validity2,
                validity1,
                validity0,
            )
            outputs.update(
                {
                    "ablation_local_prior": local_prior_restored,
                    "ablation_local_prior_hole_prediction": local_prior_prediction,
                    "ablation_local_mirrored": local_mirrored_restored,
                    "ablation_local_mirrored_hole_prediction": local_mirrored_prediction,
                }
            )
        return outputs
