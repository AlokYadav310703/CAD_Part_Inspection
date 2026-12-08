"""CLI entry point for CAD vs. Real Part Presence Inspection (Problem Statement 1)."""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Dict

from src.alignment import align_cad_to_real
from src.detector import PartPresenceDetector
from src.io_utils import discover_cases, load_case
from src.visualizer import save_outputs


def run_pipeline(input_dir: str, output_dir: str, min_pixels: int = 500) -> List[Dict]:
    """Run CAD vs. Real inspection across all discovered test cases."""
    case_dirs = discover_cases(input_dir)
    if not case_dirs:
        raise FileNotFoundError(
            f"No valid CAD test cases found under '{input_dir}'. "
            "Expected FG_00.png (or *_CAD.*), BG_*.png (or *_Real.*), Mask_00_00.bmp/zip, and 0000.json."
        )

    detector = PartPresenceDetector()
    overall_summary: List[Dict] = []

    for case_dir in case_dirs:
        case = load_case(case_dir, min_visible_pixels=min_pixels)
        print(f"\n[Case: {case.case_name}] Loaded {len(case.parts)} parts, {len(case.real_images)} real image(s)")

        for real_name, real_rgb in case.real_images:
            stem = os.path.splitext(real_name)[0]
            alignment = align_cad_to_real(case.cad_image, real_rgb, case.mask_array)
            results = detector.inspect_image(
                cad_rgb=case.cad_image,
                real_rgb=real_rgb,
                mask_arr=case.mask_array,
                parts=case.parts,
                alignment=alignment,
            )

            case_out = os.path.join(output_dir, case.case_name)
            save_outputs(
                out_dir=case_out,
                image_stem=stem,
                cad_rgb=case.cad_image,
                real_rgb=real_rgb,
                parts=case.parts,
                results=results,
                alignment=alignment,
            )

            present = [r.name for r in results if r.status == "PRESENT"]
            absent = [r.name for r in results if r.status == "ABSENT"]
            occluded = [r.name for r in results if r.status == "OCCLUDED_IN_CAD"]
            print(
                f"  - {real_name:24s} | align=({alignment.dx:+d}, {alignment.dy:+d}) "
                f"| Present={len(present):2d}, Absent={len(absent):2d}, Occluded={len(occluded):2d}"
            )
            if absent:
                print(f"      Absent parts: {', '.join(absent)}")

            overall_summary.append(
                {
                    "case": case.case_name,
                    "real_image": real_name,
                    "alignment_offset": [alignment.dx, alignment.dy],
                    "present_count": len(present),
                    "absent_count": len(absent),
                    "occluded_count": len(occluded),
                    "absent_parts": absent,
                    "output_dir": os.path.abspath(case_out),
                }
            )

    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "overall_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, indent=2)
    print(f"\nDone! Summary written to: {summary_path}")
    return overall_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify whether CAD parts are present or absent in real assembly images."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a single test case folder or parent folder containing test cases.",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Directory to store annotated images and JSON/CSV reports.",
    )
    parser.add_argument(
        "--min-pixels",
        type=int,
        default=500,
        help="Minimum visible mask area (after 3x3 opening) to treat a part as visible in CAD view.",
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.output, min_pixels=args.min_pixels)


if __name__ == "__main__":
    main()
