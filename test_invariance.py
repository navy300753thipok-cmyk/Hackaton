#!/usr/bin/env python3
"""Rotation & Flip Invariance Stress Test for script.py's my_filter.

Official README.md states the hidden test set is rotated and flipped.
This test transforms both the image and OWLv2's candidate boxes under:
  rot90, rot180, rot270, hflip, vflip
and verifies my_filter makes consistent keep/drop decisions!
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import siitec_owl as so
import bench


def transform_box(box, w, h, mode):
    x1, y1, x2, y2 = box
    if mode == "hflip":
        return [w - x2, y1, w - x1, y2]
    if mode == "vflip":
        return [x1, h - y2, x2, h - y1]
    if mode == "rot90":  # 90 deg CW: (x, y) -> (h - y, x)
        nx1, ny1 = h - y2, x1
        nx2, ny2 = h - y1, x2
        return [min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2)]
    if mode == "rot180":
        return [w - x2, h - y2, w - x1, h - y1]
    if mode == "rot270":  # 90 deg CCW: (x, y) -> (y, w - x)
        nx1, ny1 = y1, w - x2
        nx2, ny2 = y2, w - x1
        return [min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2)]
    raise ValueError(mode)


def transform_img(img, mode):
    if mode == "hflip":
        return np.ascontiguousarray(img[:, ::-1])
    if mode == "vflip":
        return np.ascontiguousarray(img[::-1, :])
    if mode == "rot90":
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    if mode == "rot180":
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_180))
    if mode == "rot270":
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))
    raise ValueError(mode)


def main():
    img_dir, records, classes = so.load_set("train", folder=str(bench.DATA_DIR))
    cache = torch.load(bench.CACHE_PATH, map_location="cpu", weights_only=True)
    finder = so.Finder(device="cpu")
    prompts, _ = bench.parse_prompts((ROOT / "prompts.txt").read_text(), classes)
    script_text = (ROOT / "script.py").read_text()
    bench.verify_script_static(script_text)
    fn = so.load_code(script_text, "my_filter")
    cands = finder.find(cache, records, prompts)

    modes = ["rot90", "rot180", "rot270", "hflip", "vflip"]
    totals = {m: [0, 0] for m in modes}  # [exact_match_imgs, total_imgs]
    f1_by_mode = {}

    for mode in modes:
        mode_found = []
        for r, ds in zip(records, cands):
            img = so.read_rgb(img_dir / r["file"])
            h, w = img.shape[:2]
            base_out = fn(img, [dict(d, box=list(d["box"])) for d in ds])
            base_keys = sorted((d["label"], round(d["score"], 4)) for d in base_out)

            t_img = transform_img(img, mode)
            t_ds = [dict(d, box=transform_box(d["box"], w, h, mode)) for d in ds]
            t_out = fn(t_img, t_ds)
            t_keys = sorted((d["label"], round(d["score"], 4)) for d in t_out)

            totals[mode][1] += 1
            if base_keys == t_keys:
                totals[mode][0] += 1

            # Map boxes back to original coordinates to check F1 preservation!
            inv = {"rot90": "rot270", "rot270": "rot90", "rot180": "rot180", "hflip": "hflip", "vflip": "vflip"}[mode]
            th, tw = t_img.shape[:2]
            back_out = [dict(d, box=transform_box(d["box"], tw, th, inv)) for d in t_out]
            mode_found.append(back_out)
        f1_m, _, _ = so.evaluate(records, mode_found, classes)
        f1_by_mode[mode] = f1_m

    base_all = so.apply_filter(fn, img_dir, records, cands)
    base_f1, _, _ = so.evaluate(records, base_all, classes)

    print(f"\n=== ROTATION & FLIP INVARIANCE STRESS TEST ({len(records)} images) ===")
    print(f"  original : F1 = {base_f1:.4f}")
    for m in modes:
        ok, tot = totals[m]
        print(f"  {m:<8} : F1 = {f1_by_mode[m]:.4f}  (exact box-set match: {ok}/{tot} = {ok/tot*100:.1f}%)")


if __name__ == "__main__":
    main()
