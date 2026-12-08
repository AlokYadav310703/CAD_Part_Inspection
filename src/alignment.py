"""CAD-to-Real spatial alignment using local edge-magnitude correlation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass
class AlignmentResult:
    """Global translation offset mapping CAD coordinates (x, y) -> Real coordinates (x+dx, y+dy)."""

    dx: int
    dy: int
    edge_cosine: float


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    return np.hypot(gx, gy)


def align_cad_to_real(
    cad_rgb: np.ndarray,
    real_rgb: np.ndarray,
    mask_arr: np.ndarray,
    max_shift_px: int = 80,
    scale_factor: int = 4,
) -> AlignmentResult:
    """Find best local translation (dx, dy) aligning CAD silhouette & internal edges to Real image.

    Restricting the search to a local window around the CAD bounding box prevents textured
    real backgrounds (e.g., patterned cloth) from hijacking global cross-correlation.
    """
    h, w = cad_rgb.shape[:2]
    sw, sh = max(1, w // scale_factor), max(1, h // scale_factor)

    cad_s = np.array(Image.fromarray(cad_rgb).resize((sw, sh), Image.BILINEAR))
    real_s = np.array(Image.fromarray(real_rgb).resize((sw, sh), Image.BILINEAR))
    mask_s = np.array(Image.fromarray(mask_arr).resize((sw, sh), Image.NEAREST))

    ys, xs = np.where(mask_s > 0)
    if len(ys) == 0:
        return AlignmentResult(dx=0, dy=0, edge_cosine=0.0)

    pad = max_shift_px // scale_factor + 10
    y0, y1 = max(0, int(ys.min()) - pad), min(sh, int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(sw, int(xs.max()) + pad)

    cad_gray = cad_s[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
    real_gray = real_s[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
    fg_mask = mask_s[y0:y1, x0:x1] > 0

    weight_mask = ndimage.binary_dilation(fg_mask, iterations=2)
    mag_cad = ndimage.gaussian_filter(_sobel_magnitude(cad_gray) * weight_mask, sigma=1.0)
    mag_real = ndimage.gaussian_filter(_sobel_magnitude(real_gray), sigma=1.0)

    mag_cad /= float(np.percentile(mag_cad[weight_mask], 99) + 1e-6)
    mag_real /= float(np.percentile(mag_real, 99) + 1e-6)

    best_score = -1e9
    best_dx = 0
    best_dy = 0
    ms = max_shift_px // scale_factor

    # Coarse 2px step search at downscaled resolution, followed by 1px refinement
    for dy in range(-ms, ms + 1, 2):
        for dx in range(-ms, ms + 1, 2):
            shifted_f = ndimage.shift(mag_cad, shift=(dy, dx), order=1, mode="constant", cval=0.0)
            shifted_w = ndimage.shift(weight_mask.astype(np.float32), shift=(dy, dx), order=0, mode="constant", cval=0.0) > 0.5
            if shifted_w.sum() < 100:
                continue
            a = shifted_f[shifted_w]
            b = mag_real[shifted_w]
            score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
            if score > best_score:
                best_score = score
                best_dx, best_dy = dx, dy

    # 1px refinement around coarse peak
    c_dx, c_dy = best_dx, best_dy
    for dy in range(c_dy - 2, c_dy + 3):
        for dx in range(c_dx - 2, c_dx + 3):
            shifted_f = ndimage.shift(mag_cad, shift=(dy, dx), order=1, mode="constant", cval=0.0)
            shifted_w = ndimage.shift(weight_mask.astype(np.float32), shift=(dy, dx), order=0, mode="constant", cval=0.0) > 0.5
            if shifted_w.sum() < 100:
                continue
            a = shifted_f[shifted_w]
            b = mag_real[shifted_w]
            score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
            if score > best_score:
                best_score = score
                best_dx, best_dy = dx, dy

    return AlignmentResult(
        dx=int(best_dx * scale_factor),
        dy=int(best_dy * scale_factor),
        edge_cosine=best_score,
    )
