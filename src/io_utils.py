"""I/O utilities for loading CAD renders, real images, stencil masks, and part maps."""

from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass
class PartSpec:
    """Metadata and clean binary mask for a single part entry in the JSON map."""

    stencil_value: int
    name: str
    visible_in_cad: bool
    pixel_area: int
    mask: np.ndarray | None
    bbox: Tuple[int, int, int, int] | None  # (x0, y0, x1, y1)


@dataclass
class CaseInput:
    """Loaded files for one CAD inspection test case directory."""

    case_name: str
    case_dir: str
    cad_image: np.ndarray
    mask_array: np.ndarray
    parts: List[PartSpec]
    real_images: List[Tuple[str, np.ndarray]]


def _find_first(case_dir: str, candidates: List[str], suffixes: Tuple[str, ...]) -> str:
    for c in candidates:
        p = os.path.join(case_dir, c)
        if os.path.exists(p):
            return p
    for fname in sorted(os.listdir(case_dir)):
        low = fname.lower()
        if low.endswith(suffixes):
            return os.path.join(case_dir, fname)
    raise FileNotFoundError(f"Could not locate required file ({candidates}) in {case_dir}")


def load_mask_array(case_dir: str) -> np.ndarray:
    """Load stencil mask from BMP/PNG or zipped mask archive; return single-channel uint8 array."""
    for fname in ["Mask_00_00.bmp", "Mask_00_00.png"]:
        p = os.path.join(case_dir, fname)
        if os.path.exists(p):
            arr = np.array(Image.open(p))
            return arr[:, :, 0] if arr.ndim == 3 else arr

    for fname in sorted(os.listdir(case_dir)):
        low = fname.lower()
        if "mask" in low and low.endswith((".bmp", ".png")):
            arr = np.array(Image.open(os.path.join(case_dir, fname)))
            return arr[:, :, 0] if arr.ndim == 3 else arr

    for fname in sorted(os.listdir(case_dir)):
        low = fname.lower()
        if "mask" in low and low.endswith(".zip"):
            with zipfile.ZipFile(os.path.join(case_dir, fname), "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith((".bmp", ".png")):
                        with zf.open(member) as f:
                            arr = np.array(Image.open(io.BytesIO(f.read())))
                            return arr[:, :, 0] if arr.ndim == 3 else arr

    raise FileNotFoundError(f"No mask (.bmp, .png, or .zip) found in {case_dir}")


def load_part_map(case_dir: str) -> List[Dict]:
    """Load part-name to stencil-value list from JSON."""
    json_path = _find_first(
        case_dir,
        ["0000.json"],
        ("_partnamestopixelmap.json", ".json"),
    )
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        first_val = next(iter(data.values()))
        if isinstance(first_val, list):
            return first_val
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported JSON schema in {json_path}")


def extract_parts(
    part_entries: List[Dict],
    mask_arr: np.ndarray,
    min_visible_pixels: int = 500,
) -> List[PartSpec]:
    """Extract clean part masks, filtering out occluded parts and 1-2px anti-aliasing fringes."""
    structure = np.ones((3, 3), dtype=bool)
    specs: List[PartSpec] = []

    for entry in part_entries:
        sv = int(entry["StencilValue"])
        name = str(entry["Name"])
        raw = mask_arr == sv
        if int(raw.sum()) < min_visible_pixels:
            specs.append(
                PartSpec(
                    stencil_value=sv,
                    name=name,
                    visible_in_cad=False,
                    pixel_area=0,
                    mask=None,
                    bbox=None,
                )
            )
            continue

        # Morphological opening strips thin anti-aliasing boundary speckles between adjacent IDs
        opened = ndimage.binary_opening(raw, structure=structure)
        area = int(opened.sum())
        if area < min_visible_pixels:
            specs.append(
                PartSpec(
                    stencil_value=sv,
                    name=name,
                    visible_in_cad=False,
                    pixel_area=0,
                    mask=None,
                    bbox=None,
                )
            )
            continue

        ys, xs = np.where(opened)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        specs.append(
            PartSpec(
                stencil_value=sv,
                name=name,
                visible_in_cad=True,
                pixel_area=area,
                mask=opened,
                bbox=bbox,
            )
        )

    return specs


def load_case(case_dir: str, min_visible_pixels: int = 500) -> CaseInput:
    """Load all CAD, real, mask, and JSON assets for a test case folder."""
    cad_path = _find_first(case_dir, ["FG_00.png"], ("_cad.png", "_cad.jpg", "_cad.jpeg"))
    cad_img = np.array(Image.open(cad_path).convert("RGB"))

    mask_arr = load_mask_array(case_dir)
    part_entries = load_part_map(case_dir)
    parts = extract_parts(part_entries, mask_arr, min_visible_pixels=min_visible_pixels)

    real_files: List[str] = []
    for fname in sorted(os.listdir(case_dir)):
        low = fname.lower()
        if not low.endswith((".png", ".jpg", ".jpeg")):
            continue
        if fname.startswith("BG_") or "_real." in low:
            real_files.append(fname)

    if not real_files:
        raise FileNotFoundError(f"No real images (BG_*.png or *_Real.*) found in {case_dir}")

    real_images = [
        (fname, np.array(Image.open(os.path.join(case_dir, fname)).convert("RGB")))
        for fname in real_files
    ]

    case_name = os.path.basename(os.path.abspath(case_dir))
    return CaseInput(
        case_name=case_name,
        case_dir=case_dir,
        cad_image=cad_img,
        mask_array=mask_arr,
        parts=parts,
        real_images=real_images,
    )


def discover_cases(root_dir: str) -> List[str]:
    """Discover one or more valid test case directories under root_dir."""
    cases: List[str] = []

    def _is_case(d: str) -> bool:
        files = {f.lower() for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))}
        has_json = any(f.endswith(".json") for f in files)
        has_cad = "fg_00.png" in files or any("_cad." in f for f in files)
        has_real = any(f.startswith("bg_") or "_real." in f for f in files)
        return has_json and has_cad and has_real

    if _is_case(root_dir):
        cases.append(root_dir)

    for entry in sorted(os.listdir(root_dir)):
        sub = os.path.join(root_dir, entry)
        if os.path.isdir(sub) and not entry.startswith(".") and _is_case(sub):
            cases.append(sub)

    return cases
