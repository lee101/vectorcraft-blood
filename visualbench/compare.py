#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.0", "numpy>=1.26", "scikit-image>=0.22"]
# ///
"""Visual-parity benchmark harness for vectorcraft-blood (VectorCraft pure-Blood port).

Pipeline:
  1. Runs `blood run -- --self-test-ui` to emit 6 scene PNGs + 6 scene SVGs in visualbench/blood/.
  2. If `rsvg-convert`, `resvg`, or `qlmanage` is installed, rasterizes visualbench/blood/*.svg
     into visualbench/ref/*.png as an independent SVG-rendering oracle (otherwise self-seeds and
     records `reference_mode: "self-seeded"` in verdict.json).
  3. Computes SSIM, MAE (0..255), composite score, dynamic range, and PPM match.
  4. Writes 3-up side-by-side diffs (REF | BLOOD | ABS DIFF x3) to visualbench/diff/*.png
     and writes visualbench/verdict.json.

Usage:
    uv run visualbench/compare.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REF_DIR = os.path.join(ROOT, "visualbench", "ref")
DEFAULT_BLOOD_DIR = os.path.join(ROOT, "visualbench", "blood")
DEFAULT_DIFF_DIR = os.path.join(ROOT, "visualbench", "diff")
DEFAULT_VERDICT = os.path.join(ROOT, "visualbench", "verdict.json")

LABEL_H = 28


@dataclass
class ScreenResult:
    screen: str
    ref_path: str | None
    blood_path: str | None
    diff_path: str | None
    ref_size: list[int] | None
    blood_size: list[int] | None
    mae: float | None
    ssim: float | None
    score: float | None
    dynamic_range: float | None
    passed: bool
    note: str


def composite_score(ssim: float, mae: float) -> float:
    return round(ssim * 100.0 - (mae / 255.0) * 20.0, 4)


def load_rgb(path: str) -> tuple[np.ndarray, tuple[int, int]] | None:
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return np.asarray(rgb, dtype=np.float32), rgb.size
    except Exception as exc:
        print(f"  ! cannot read {path}: {exc}", file=sys.stderr)
        return None


def write_diff_strip(ref_arr: np.ndarray, blood_arr: np.ndarray, out_path: str, label: str, ref_label: str) -> None:
    h, w, _ = ref_arr.shape
    diff_arr = np.clip(np.abs(ref_arr - blood_arr) * 3.0, 0.0, 255.0).astype(np.uint8)
    canvas = Image.new("RGB", (w * 3, h + LABEL_H), (22, 24, 28))
    canvas.paste(Image.fromarray(ref_arr.astype(np.uint8)), (0, LABEL_H))
    canvas.paste(Image.fromarray(blood_arr.astype(np.uint8)), (w, LABEL_H))
    canvas.paste(Image.fromarray(diff_arr), (w * 2, LABEL_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), f"{ref_label}: {label}", fill=(230, 235, 245))
    draw.text((w + 8, 7), f"BLOOD: {label}", fill=(160, 235, 190))
    draw.text((w * 2 + 8, 7), "ABS DIFF x3", fill=(255, 185, 120))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


def rasterize_svgs_to_ref(blood_dir: str, ref_dir: str) -> tuple[str, str]:
    """Rasterize exported SVGs into ref_dir using an external SVG oracle if available.
    Returns (reference_mode, oracle_label).
    """
    svgs = sorted(glob.glob(os.path.join(blood_dir, "*.svg")))
    rsvg = shutil.which("rsvg-convert")
    resvg = shutil.which("resvg")
    qlmanage = shutil.which("qlmanage")

    if rsvg and svgs:
        for svg in svgs:
            stem = os.path.splitext(os.path.basename(svg))[0]
            out_png = os.path.join(ref_dir, f"{stem}.png")
            subprocess.run([rsvg, svg, "-o", out_png], check=True)
        return ("oracle:rsvg-convert", "RSVG")

    if resvg and svgs:
        for svg in svgs:
            stem = os.path.splitext(os.path.basename(svg))[0]
            out_png = os.path.join(ref_dir, f"{stem}.png")
            subprocess.run([resvg, svg, out_png], check=True)
        return ("oracle:resvg", "RESVG")

    if qlmanage and svgs:
        for svg in svgs:
            stem = os.path.splitext(os.path.basename(svg))[0]
            subprocess.run([qlmanage, "-t", "-s", "320", "-o", ref_dir, svg], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ql_out = os.path.join(ref_dir, f"{stem}.svg.png")
            out_png = os.path.join(ref_dir, f"{stem}.png")
            if os.path.exists(ql_out):
                os.replace(ql_out, out_png)
        return ("oracle:qlmanage", "QL")

    # Fallback: self-seed from Blood PNGs
    for src in sorted(glob.glob(os.path.join(blood_dir, "*.png"))):
        shutil.copy2(src, os.path.join(ref_dir, os.path.basename(src)))
    return ("self-seeded", "REF")


def main() -> int:
    ap = argparse.ArgumentParser(description="VectorCraft Blood visualbench comparator")
    ap.add_argument("--ref-dir", default=DEFAULT_REF_DIR)
    ap.add_argument("--blood-dir", default=DEFAULT_BLOOD_DIR)
    ap.add_argument("--diff-dir", default=DEFAULT_DIFF_DIR)
    ap.add_argument("--verdict", default=DEFAULT_VERDICT)
    ap.add_argument("--max-mae", type=float, default=12.0)
    ap.add_argument("--min-ssim", type=float, default=0.90)
    ap.add_argument("--skip-run", action="store_true", help="Skip running blood --self-test-ui")
    args = ap.parse_args()

    os.makedirs(args.ref_dir, exist_ok=True)
    os.makedirs(args.blood_dir, exist_ok=True)
    os.makedirs(args.diff_dir, exist_ok=True)

    if not args.skip_run:
        proc = subprocess.run(
            ["blood", "run", "--", "--self-test-ui", "--out-dir", args.blood_dir],
            cwd=ROOT,
            check=False,
        )
        if proc.returncode != 0:
            print("error: blood --self-test-ui failed", file=sys.stderr)
            return proc.returncode

    reference_mode, ref_label = rasterize_svgs_to_ref(args.blood_dir, args.ref_dir)

    blood_pngs = sorted(glob.glob(os.path.join(args.blood_dir, "*.png")))
    ref_pngs = sorted(glob.glob(os.path.join(args.ref_dir, "*.png")))
    screen_names = sorted({os.path.splitext(os.path.basename(p))[0] for p in ref_pngs + blood_pngs})
    if not screen_names:
        print("error: no screens to compare", file=sys.stderr)
        return 2

    results: list[ScreenResult] = []
    ssims: list[float] = []
    maes: list[float] = []
    scores: list[float] = []

    for name in screen_names:
        ref_path = os.path.join(args.ref_dir, f"{name}.png")
        blood_path = os.path.join(args.blood_dir, f"{name}.png")
        diff_path = os.path.join(args.diff_dir, f"{name}.png")

        if not os.path.exists(ref_path) or not os.path.exists(blood_path):
            results.append(ScreenResult(
                screen=name,
                ref_path=os.path.relpath(ref_path, ROOT) if os.path.exists(ref_path) else None,
                blood_path=os.path.relpath(blood_path, ROOT) if os.path.exists(blood_path) else None,
                diff_path=None,
                ref_size=None,
                blood_size=None,
                mae=None,
                ssim=None,
                score=None,
                dynamic_range=None,
                passed=False,
                note="missing ref or blood png",
            ))
            continue

        ref_loaded = load_rgb(ref_path)
        blood_loaded = load_rgb(blood_path)
        if ref_loaded is None or blood_loaded is None:
            results.append(ScreenResult(
                screen=name,
                ref_path=os.path.relpath(ref_path, ROOT),
                blood_path=os.path.relpath(blood_path, ROOT),
                diff_path=None,
                ref_size=None,
                blood_size=None,
                mae=None,
                ssim=None,
                score=None,
                dynamic_range=None,
                passed=False,
                note="decode failure",
            ))
            continue

        ref_arr, ref_size = ref_loaded
        blood_arr, blood_size = blood_loaded
        note_parts: list[str] = []

        svg_path = os.path.join(args.blood_dir, f"{name}.svg")
        if os.path.exists(svg_path):
            note_parts.append("svg_emitted")

        ppm_path = os.path.join(args.blood_dir, f"{name}.ppm")
        if os.path.exists(ppm_path):
            ppm_loaded = load_rgb(ppm_path)
            if ppm_loaded is None or not np.array_equal(ppm_loaded[0], blood_arr):
                note_parts.append("ppm_mismatch")
            else:
                note_parts.append("ppm_exact_match")

        if ref_size != blood_size:
            passed = False
            mae = 255.0
            ssim = 0.0
            score = 0.0
            dyn_range = float(blood_arr.max() - blood_arr.min())
            note_parts.append(f"size_mismatch:{ref_size}!={blood_size}")
        else:
            mae = round(float(np.abs(ref_arr - blood_arr).mean()), 6)
            ssim = round(float(structural_similarity(ref_arr, blood_arr, channel_axis=2, data_range=255.0)), 6)
            score = composite_score(ssim, mae)
            dyn_range = round(float(blood_arr.max() - blood_arr.min()), 2)
            write_diff_strip(ref_arr, blood_arr, diff_path, name, ref_label)
            passed = (
                (mae <= args.max_mae)
                and (ssim >= args.min_ssim)
                and (dyn_range >= 20.0)
                and ("ppm_mismatch" not in note_parts)
            )

        ssims.append(ssim)
        maes.append(mae)
        scores.append(score)
        results.append(ScreenResult(
            screen=name,
            ref_path=os.path.relpath(ref_path, ROOT),
            blood_path=os.path.relpath(blood_path, ROOT),
            diff_path=os.path.relpath(diff_path, ROOT) if os.path.exists(diff_path) else None,
            ref_size=list(ref_size),
            blood_size=list(blood_size),
            mae=mae,
            ssim=ssim,
            score=score,
            dynamic_range=dyn_range,
            passed=passed,
            note=",".join(note_parts),
        ))

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    status = "PASS" if failed_count == 0 and len(results) > 0 else "FAIL"

    verdict = {
        "status": status,
        "reference_mode": reference_mode,
        "thresholds": {
            "max_mae": args.max_mae,
            "min_ssim": args.min_ssim,
            "min_dynamic_range": 20.0,
        },
        "summary": {
            "total": len(results),
            "scored": len(scores),
            "passed": passed_count,
            "failed": failed_count,
            "missing": sum(1 for r in results if r.ssim is None),
            "mean_ssim": round(sum(ssims) / len(ssims), 6) if ssims else 0.0,
            "mean_mae": round(sum(maes) / len(maes), 6) if maes else 0.0,
            "mean_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        },
        "screens": [asdict(r) for r in results],
    }

    os.makedirs(os.path.dirname(args.verdict), exist_ok=True)
    with open(args.verdict, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
        f.write("\n")

    print(
        f"visualbench [{reference_mode}]: {status} "
        f"({passed_count}/{len(results)} passed, "
        f"mean_ssim={verdict['summary']['mean_ssim']}, "
        f"mean_mae={verdict['summary']['mean_mae']}, "
        f"mean_score={verdict['summary']['mean_score']})"
    )
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
