"""Visualization and structured report generation for CAD vs. Real inspection."""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .alignment import AlignmentResult
from .detector import PartDetectionResult
from .io_utils import PartSpec

GREEN = (34, 197, 94)
RED = (239, 68, 68)
YELLOW = (250, 204, 21)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _overlay_masks(
    base_rgb: np.ndarray,
    parts_by_sv: Dict[int, PartSpec],
    results: List[PartDetectionResult],
    use_real_shift: bool,
    show_present: bool,
    show_absent: bool,
    skip_large_structural: bool = True,
) -> Image.Image:
    """Render semi-transparent mask fills, crisp contours, bounding boxes, and part labels."""
    h, w = base_rgb.shape[:2]
    canvas = base_rgb.astype(np.float32).copy()

    # Draw largest parts first (if included), small fasteners on top
    ordered = sorted(
        [r for r in results if r.status != "OCCLUDED_IN_CAD"],
        key=lambda r: r.pixel_area,
        reverse=True,
    )

    contours_to_draw: List[tuple] = []
    boxes_to_draw: List[tuple] = []

    for r in ordered:
        if r.status == "PRESENT" and not show_present:
            continue
        if r.status == "ABSENT" and not show_absent:
            continue

        is_large = (r.pixel_area / float(h * w)) >= 0.05
        spec = parts_by_sv.get(r.stencil_value)
        if spec is None or spec.mask is None:
            continue

        color = GREEN if r.status == "PRESENT" else RED
        mask = spec.mask

        if use_real_shift:
            dx, dy = r.local_shift
            shifted = np.zeros_like(mask)
            sy0, sy1 = max(0, dy), min(h, h + dy)
            sx0, sx1 = max(0, dx), min(w, w + dx)
            cy0, cy1 = max(0, -dy), min(h, h - dy)
            cx0, cx1 = max(0, -dx), min(w, w - dx)
            if sy1 > sy0 and sx1 > sx0:
                shifted[sy0:sy1, sx0:sx1] = mask[cy0:cy1, cx0:cx1]
            mask = shifted

        # Keep large housing parts subtle (thin outline only) so fasteners remain crystal clear
        alpha = 0.08 if (is_large and skip_large_structural) else 0.35
        color_arr = np.array(color, dtype=np.float32)
        canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color_arr

        # Crisp border contour
        edge = mask ^ ndimage.binary_erosion(mask, iterations=4)
        contours_to_draw.append((edge, color))

        bbox = r.bbox_real if use_real_shift else r.bbox_cad
        if bbox is not None and not (is_large and skip_large_structural):
            boxes_to_draw.append((bbox, color, r.name, r.status, r.confidence))

    for edge, color in contours_to_draw:
        canvas[edge] = np.array(color, dtype=np.float32)

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font = _load_font(max(18, int(min(h, w) * 0.015)))

    placed_labels: List[tuple] = []

    def _overlaps(a: tuple, b: tuple) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    for bbox, color, name, status, conf in boxes_to_draw:
        x0, y0, x1, y1 = bbox
        draw.rectangle([x0, y0, x1, y1], outline=color, width=max(3, w // 700))
        short_name = name if len(name) <= 22 else name[:19] + "..."
        label = f"{short_name} [{status} {conf:.2f}]"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pill_w, pill_h = tw + 10, th + 8
        lx = min(max(4, x0), max(4, w - pill_w - 4))

        # Try placing above bbox, below bbox, then stepping vertically to avoid overlapping pills
        candidates_y = [
            max(4, y0 - pill_h - 4),
            min(h - pill_h - 4, y1 + 4),
        ]
        for step in range(1, 5):
            candidates_y.append(max(4, y0 - pill_h - 4 - step * (pill_h + 4)))
            candidates_y.append(min(h - pill_h - 4, y1 + 4 + step * (pill_h + 4)))

        ly = candidates_y[0]
        for cy in candidates_y:
            cand_rect = (lx, cy, lx + pill_w, cy + pill_h)
            if not any(_overlaps(cand_rect, prev) for prev in placed_labels):
                ly = cy
                break

        rect = (lx, ly, lx + pill_w, ly + pill_h)
        placed_labels.append(rect)
        draw.rectangle(rect, fill=color)
        draw.text((lx + 5, ly + 2), label, fill=(255, 255, 255), font=font)

    return img


def save_outputs(
    out_dir: str,
    image_stem: str,
    cad_rgb: np.ndarray,
    real_rgb: np.ndarray,
    parts: List[PartSpec],
    results: List[PartDetectionResult],
    alignment: AlignmentResult,
) -> Dict[str, str]:
    """Generate highlighted CAD, highlighted Real, side-by-side comparison, and JSON/CSV reports."""
    os.makedirs(out_dir, exist_ok=True)
    parts_by_sv = {p.stencil_value: p for p in parts}

    # 1. Highlighted CAD (Green = present in Real, Red = absent in Real)
    cad_all = _overlay_masks(
        cad_rgb, parts_by_sv, results, use_real_shift=False, show_present=True, show_absent=True
    )
    # 2. Highlighted Real (Green = present, Red = expected-location absent)
    real_all = _overlay_masks(
        real_rgb, parts_by_sv, results, use_real_shift=True, show_present=True, show_absent=True
    )
    # 3. Absent-only Real highlight (explicitly satisfies Requirement 2)
    real_absent = _overlay_masks(
        real_rgb, parts_by_sv, results, use_real_shift=True, show_present=False, show_absent=True
    )

    # 4. Side-by-side comparison banner
    h, w = cad_rgb.shape[:2]
    banner_h = max(70, int(h * 0.04))
    comp = Image.new("RGB", (w * 2, h + banner_h), (20, 24, 32))
    comp.paste(cad_all, (0, banner_h))
    comp.paste(real_all, (w, banner_h))

    draw = ImageDraw.Draw(comp)
    title_font = _load_font(max(24, int(banner_h * 0.45)))
    n_pres = sum(1 for r in results if r.status == "PRESENT")
    n_abs = sum(1 for r in results if r.status == "ABSENT")
    n_occ = sum(1 for r in results if r.status == "OCCLUDED_IN_CAD")

    draw.text((24, 14), f"CAD Reference ({image_stem})", fill=(220, 230, 245), font=title_font)
    draw.text(
        (w + 24, 14),
        f"Real Image | Present: {n_pres} (Green) | Absent: {n_abs} (Red) | Occluded in CAD: {n_occ}",
        fill=(220, 230, 245),
        font=title_font,
    )

    paths = {
        "comparison": os.path.join(out_dir, f"{image_stem}_comparison.png"),
        "cad_highlighted": os.path.join(out_dir, f"{image_stem}_cad_highlighted.png"),
        "real_highlighted": os.path.join(out_dir, f"{image_stem}_real_highlighted.png"),
        "real_absent_only": os.path.join(out_dir, f"{image_stem}_real_absent_only.png"),
        "json_report": os.path.join(out_dir, f"{image_stem}_report.json"),
        "csv_report": os.path.join(out_dir, f"{image_stem}_report.csv"),
    }

    # Resize side-by-side to max 3200px wide for crisp yet lightweight sharing
    if comp.width > 3200:
        new_h = int(comp.height * (3200 / comp.width))
        comp.resize((3200, new_h), Image.LANCZOS).save(paths["comparison"])
    else:
        comp.save(paths["comparison"])

    cad_all.save(paths["cad_highlighted"])
    real_all.save(paths["real_highlighted"])
    real_absent.save(paths["real_absent_only"])

    # Structured JSON & CSV reports
    records = []
    for r in results:
        records.append(
            {
                "stencil_value": r.stencil_value,
                "part_name": r.name,
                "status": r.status,
                "confidence": round(r.confidence, 4),
                "pixel_area": r.pixel_area,
                "edge_cosine": round(r.edge_cosine, 4),
                "deep_cosine": round(r.deep_cosine, 4),
                "cad_interior_grad": round(r.cad_interior_grad, 2),
                "real_interior_grad": round(r.real_interior_grad, 2),
                "object_brightness_diff": round(r.object_brightness_diff, 2),
                "local_shift_xy": list(r.local_shift),
            }
        )

    payload = {
        "image": image_stem,
        "global_alignment_offset_xy": [alignment.dx, alignment.dy],
        "global_alignment_edge_cosine": round(alignment.edge_cosine, 4),
        "summary": {
            "visible_in_cad": n_pres + n_abs,
            "present_in_real": n_pres,
            "absent_in_real": n_abs,
            "occluded_in_cad": n_occ,
            "absent_parts": [r.name for r in results if r.status == "ABSENT"],
        },
        "parts": records,
    }
    with open(paths["json_report"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pd.DataFrame(records).to_csv(paths["csv_report"], index=False)
    return paths
