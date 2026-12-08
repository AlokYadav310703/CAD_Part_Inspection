"""Hybrid deep-feature + structural edge detector for CAD part presence verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torchvision import models

from .alignment import AlignmentResult
from .io_utils import PartSpec


@dataclass
class PartDetectionResult:
    """Inspection result for one part from the CAD JSON map."""

    stencil_value: int
    name: str
    status: str  # "PRESENT", "ABSENT", or "OCCLUDED_IN_CAD"
    confidence: float
    pixel_area: int
    edge_cosine: float
    deep_cosine: float
    cad_interior_grad: float
    real_interior_grad: float
    object_brightness_diff: float
    local_shift: Tuple[int, int]
    bbox_cad: Optional[Tuple[int, int, int, int]]
    bbox_real: Optional[Tuple[int, int, int, int]]


class PartPresenceDetector:
    """Combines ResNet18 spatial features with local gradient correlation and 3D relief cues."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        backbone.eval()
        # Use layer3 spatial grid (14x14x256 for 224x224) to preserve local part geometry
        self.spatial_net = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        ).to(self.device)
        self.preprocess = weights.transforms()

    def _spatial_feature_map(self, rgb_crop: np.ndarray) -> torch.Tensor:
        """Compute L2-normalized spatial feature grid (C, 14, 14) on grayscale-3ch crop."""
        # Grayscale conversion suppresses synthetic-CAD vs. real-metal color domain shift
        pil = Image.fromarray(rgb_crop).convert("L").convert("RGB")
        tensor = self.preprocess(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.spatial_net(tensor)
            feat = F.normalize(feat, dim=1)
        return feat.squeeze(0).cpu()

    @staticmethod
    def _sobel_mag(gray: np.ndarray) -> np.ndarray:
        gx = ndimage.sobel(gray, axis=1)
        gy = ndimage.sobel(gray, axis=0)
        return np.hypot(gx, gy)

    def inspect_image(
        self,
        cad_rgb: np.ndarray,
        real_rgb: np.ndarray,
        mask_arr: np.ndarray,
        parts: List[PartSpec],
        alignment: AlignmentResult,
    ) -> List[PartDetectionResult]:
        """Evaluate every part in the CAD map against the aligned Real image."""
        h, w = cad_rgb.shape[:2]
        total_pixels = float(h * w)
        cad_fg_mask = mask_arr > 0

        cad_gray = cad_rgb.astype(np.float32).mean(axis=2)
        real_gray = real_rgb.astype(np.float32).mean(axis=2)
        mag_cad = self._sobel_mag(cad_gray)
        mag_real = self._sobel_mag(real_gray)

        # Smooth magnitude maps slightly for sub-pixel tolerance during local part refinement
        mag_cad_sm = ndimage.gaussian_filter(mag_cad, sigma=1.5)
        mag_real_sm = ndimage.gaussian_filter(mag_real, sigma=1.5)

        results: List[PartDetectionResult] = []

        for part in parts:
            if not part.visible_in_cad or part.mask is None or part.bbox is None:
                results.append(
                    PartDetectionResult(
                        stencil_value=part.stencil_value,
                        name=part.name,
                        status="OCCLUDED_IN_CAD",
                        confidence=1.0,
                        pixel_area=0,
                        edge_cosine=0.0,
                        deep_cosine=0.0,
                        cad_interior_grad=0.0,
                        real_interior_grad=0.0,
                        object_brightness_diff=0.0,
                        local_shift=(0, 0),
                        bbox_cad=None,
                        bbox_real=None,
                    )
                )
                continue

            x0_b, y0_b, x1_b, y1_b = part.bbox
            sz = max(x1_b - x0_b, y1_b - y0_b)
            pad = max(15, int(0.15 * sz))
            y0, y1 = max(0, y0_b - pad), min(h, y1_b + pad + 1)
            x0, x1 = max(0, x0_b - pad), min(w, x1_b + pad + 1)

            pm = part.mask[y0:y1, x0:x1]
            dil = ndimage.binary_dilation(pm, iterations=4)
            erode_iters = max(2, min(8, int(0.08 * sz)))
            inner = ndimage.binary_erosion(pm, iterations=erode_iters)
            if int(inner.sum()) < 50:
                inner = pm

            # Local fine shift search (+/-12 px around global alignment) to handle minor perspective drift
            mf_vec = mag_cad_sm[y0:y1, x0:x1][dil]
            mf_norm = float(np.linalg.norm(mf_vec) + 1e-6)
            best_mcos = -1.0
            best_sdx, best_sdy = 0, 0

            for sdy in range(-12, 13, 4):
                for sdx in range(-12, 13, 4):
                    ry0, ry1 = y0 + alignment.dy + sdy, y1 + alignment.dy + sdy
                    rx0, rx1 = x0 + alignment.dx + sdx, x1 + alignment.dx + sdx
                    if ry0 < 0 or rx0 < 0 or ry1 > h or rx1 > w:
                        continue
                    mr_vec = mag_real_sm[ry0:ry1, rx0:rx1][dil]
                    mcos = float(np.dot(mf_vec, mr_vec) / (mf_norm * float(np.linalg.norm(mr_vec) + 1e-6)))
                    if mcos > best_mcos:
                        best_mcos = mcos
                        best_sdx, best_sdy = sdx, sdy

            if best_mcos < 0:
                best_mcos = 0.0

            ry0 = max(0, min(h - (y1 - y0), y0 + alignment.dy + best_sdy))
            ry1 = ry0 + (y1 - y0)
            rx0 = max(0, min(w - (x1 - x0), x0 + alignment.dx + best_sdx))
            rx1 = rx0 + (x1 - x0)

            # Spatial ResNet18 similarity inside dilated part mask
            f_cad = self._spatial_feature_map(cad_rgb[y0:y1, x0:x1])
            f_real = self._spatial_feature_map(real_rgb[ry0:ry1, rx0:rx1])
            pm_14 = (
                F.interpolate(
                    torch.from_numpy(dil.astype(np.float32))[None, None],
                    size=(14, 14),
                    mode="area",
                ).squeeze()
                > 0.1
            )
            cos_map = (f_cad * f_real).sum(dim=0)
            deep_cos = float(cos_map[pm_14].mean()) if int(pm_14.sum()) > 0 else float(cos_map.mean())

            # Interior gradient energy & object-relative brightness relief
            cad_in_g = float(mag_cad[y0:y1, x0:x1][inner].mean())
            real_in_g = float(mag_real[ry0:ry1, rx0:rx1][inner].mean())

            ring = ndimage.binary_dilation(pm, iterations=max(10, int(0.15 * sz))) & (
                ~ndimage.binary_dilation(pm, iterations=4)
            )
            ring_on_obj = ring & cad_fg_mask[y0:y1, x0:x1]
            on_obj_frac = float(ring_on_obj.sum()) / float(max(1, int(ring.sum())))

            if int(ring_on_obj.sum()) > 30:
                ring_mean = float(real_gray[ry0:ry1, rx0:rx1][ring_on_obj].mean())
                in_mean = float(real_gray[ry0:ry1, rx0:rx1][inner].mean())
                b_diff_obj = in_mean - ring_mean
            else:
                b_diff_obj = 0.0

            is_compact_mounted = (part.pixel_area / total_pixels < 0.02) and (on_obj_frac > 0.70)

            # Combined presence decision and confidence
            status, confidence = self._classify_part(
                is_compact_mounted=is_compact_mounted,
                edge_cos=best_mcos,
                deep_cos=deep_cos,
                cad_in_g=cad_in_g,
                real_in_g=real_in_g,
                b_diff_obj=b_diff_obj,
            )

            bbox_real = (
                max(0, x0_b + alignment.dx + best_sdx),
                max(0, y0_b + alignment.dy + best_sdy),
                min(w - 1, x1_b + alignment.dx + best_sdx),
                min(h - 1, y1_b + alignment.dy + best_sdy),
            )

            results.append(
                PartDetectionResult(
                    stencil_value=part.stencil_value,
                    name=part.name,
                    status=status,
                    confidence=confidence,
                    pixel_area=part.pixel_area,
                    edge_cosine=best_mcos,
                    deep_cosine=deep_cos,
                    cad_interior_grad=cad_in_g,
                    real_interior_grad=real_in_g,
                    object_brightness_diff=b_diff_obj,
                    local_shift=(alignment.dx + best_sdx, alignment.dy + best_sdy),
                    bbox_cad=part.bbox,
                    bbox_real=bbox_real,
                )
            )

        return results

    @staticmethod
    def _classify_part(
        is_compact_mounted: bool,
        edge_cos: float,
        deep_cos: float,
        cad_in_g: float,
        real_in_g: float,
        b_diff_obj: float,
    ) -> Tuple[str, float]:
        """Classify part presence and compute calibrated confidence in [0, 1]."""
        # 1. Missing / painted-over region check (near-zero structure or collapsed edges)
        if edge_cos < 0.25:
            conf = float(np.clip(1.0 - edge_cos / 0.25, 0.55, 0.99))
            return "ABSENT", conf

        if cad_in_g > 12.0 and real_in_g < 4.0:
            return "ABSENT", 0.98

        # 2. Compact surface-mounted parts (bolts, nuts, washers): verify 3D texture & relief
        if is_compact_mounted:
            # Empty recessed hole (weak edge match + flat/hollow interior without 3D fastener head)
            if edge_cos < 0.39 and real_in_g < 22.0:
                score = 0.5 * (edge_cos / 0.39) + 0.5 * (real_in_g / 22.0)
                return "ABSENT", float(np.clip(1.0 - score * 0.45, 0.62, 0.95))

            # Occluded/scribbled fastener head (darkened interior + collapsed relative gradient + low ResNet similarity)
            grad_ratio = real_in_g / max(cad_in_g, 1.0)
            if b_diff_obj < -2.0 and grad_ratio < 0.72 and deep_cos < 0.47:
                return "ABSENT", 0.85

        # Present: aggregate structural + semantic confidence
        base_score = 0.55 * min(1.0, edge_cos / 0.55) + 0.45 * min(1.0, deep_cos / 0.60)
        return "PRESENT", float(np.clip(0.50 + 0.49 * base_score, 0.55, 0.99))
