#!/usr/bin/env python3
"""Fast single-category prompt evaluator for Explorer subagents.

Evaluates ONLY on the Search split (70%) so the Validation split (30%) remains
strictly held-out for the Planner to verify generalization without overfitting!
With --with-filter, also evaluates Search F1 AFTER script.py's my_filter.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import siitec_owl as so
import bench

COARSE_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=["bottle", "hazelnut", "metal_nut"])
    ap.add_argument("--file", required=True, help="Path to prompts file to evaluate")
    ap.add_argument("--with-filter", action="store_true", help="Also evaluate Search split AFTER script.py my_filter")
    args = ap.parse_args()

    img_dir, records, classes = so.load_set("train", folder=str(bench.DATA_DIR))
    split = bench.get_or_build_split(records)
    cat_classes = [c for c in classes if so.CLASS_INFO[c][0] == args.category]

    search_idx = [i for i in split["search"] if records[i]["category"] == args.category]
    sub_records = [records[i] for i in search_idx]

    cache_all = torch.load(bench.CACHE_PATH, map_location="cpu", weights_only=True)
    ii = torch.tensor(search_idx)
    sub_cache = {k: v[ii] for k, v in cache_all.items()}

    finder = so.Finder(device="cpu")
    prompts_text = Path(args.file).read_text()
    prompts_all, errors = bench.parse_prompts(prompts_text, classes)
    if errors:
        print(f"SYNTAX ERRORS: {errors}")
        sys.exit(1)

    prompts = {c: prompts_all.get(c, []) for c in cat_classes}
    for c, ps in prompts.items():
        for p in ps:
            ntok = len(finder.proc.tokenizer(p.lstrip("-").strip())["input_ids"])
            if ntok > 16:
                print(f"WARNING (>16 tokens, truncated): [{c}] '{p}' ({ntok} tokens)")

    candidates = finder.find(sub_cache, sub_records, prompts)
    _, raw_per, _ = so.evaluate(sub_records, candidates, cat_classes)

    filt_per = None
    filt_score = None
    if args.with_filter:
        script_text = (ROOT / "script.py").read_text()
        bench.verify_script_static(script_text)
        fn = so.load_code(script_text, "my_filter")
        found = so.apply_filter(fn, img_dir, sub_records, candidates)
        bench.verify_boxes_from_owlv2(sub_records, candidates, found)
        filt_score, filt_per, _ = so.evaluate(sub_records, found, cat_classes)

    print(f"\n=== SEARCH SPLIT (70%) [{args.category}] ({len(sub_records)} imgs) ===")
    hdr = f"{'Class':<22} {'RawRec':>10} | {'BestF1':>7} {'@thr':>5} {'TP/FP/FN':>11}"
    if filt_per is not None:
        hdr += f" | {'FiltF1':>7} {'TP/FP/FN':>11}"
    print(hdr)
    print("-" * len(hdr))
    best_f1s = []
    for c in cat_classes:
        rv = raw_per[c]
        gt = rv["tp"] + rv["fn"]
        best = (-1.0, 0.03, None)
        for th in COARSE_THRESHOLDS:
            fc = [[d for d in ds if d["label"] == c and d["score"] >= th] for ds in candidates]
            _, pc, _ = so.evaluate(sub_records, fc, cat_classes)
            if pc[c]["f1"] > best[0]:
                best = (pc[c]["f1"], th, pc[c])
        best_f1s.append(best[0])
        bv = best[2]
        line = (
            f"{c:<22} {rv['tp']:>2}/{gt:<2} ({rv['r']*100:>3.0f}%) | "
            f"{best[0]:>7.3f} {best[1]:>5.2f} {bv['tp']:>3}/{bv['fp']:<3}/{bv['fn']:<3}"
        )
        if filt_per is not None:
            fv = filt_per[c]
            line += f" | {fv['f1']:>7.3f} {fv['tp']:>3}/{fv['fp']:<3}/{fv['fn']:<3}"
        print(line)
    print("-" * len(hdr))
    msg = f"Category Mean Best-Thr F1: {np.mean(best_f1s):.4f}"
    if filt_score is not None:
        msg += f"  |  Filtered Search F1: {filt_score:.4f}"
    print(msg + "\n")


if __name__ == "__main__":
    main()
