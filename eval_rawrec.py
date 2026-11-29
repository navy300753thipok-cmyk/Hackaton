#!/usr/bin/env python3
"""Fast prompt vocabulary coverage evaluator for Wave 3 flash_lite Explorers.

Reports:
  - Full-dataset RawRec (pure OWLv2 prompt vocabulary recall before my_filter)
  - Search-split Filtered F1 (after script.py's my_filter)
Never exposes Val-split filtered F1 so Explorer cannot overfit Val!
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
sys.path.insert(0, str(ROOT))

import torch
import siitec_owl as so
import bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=["bottle", "hazelnut", "metal_nut"])
    ap.add_argument("--file", required=True)
    args = ap.parse_args()

    img_dir, records, classes = so.load_set("train", folder=str(bench.DATA_DIR))
    split = bench.get_or_build_split(records)
    cat_classes = [c for c in classes if so.CLASS_INFO[c][0] == args.category]
    cat_idx = [i for i, r in enumerate(records) if r["category"] == args.category]
    srch_set = set(split["search"])

    sub_records = [records[i] for i in cat_idx]
    cache_all = torch.load(bench.CACHE_PATH, map_location="cpu", weights_only=True)
    sub_cache = {k: v[torch.tensor(cat_idx)] for k, v in cache_all.items()}

    finder = so.Finder(device="cpu")
    prompts_all, errors = bench.parse_prompts(Path(args.file).read_text(), classes)
    if errors:
        print(f"SYNTAX ERRORS: {errors}")
        sys.exit(1)
    prompts = {c: prompts_all.get(c, []) for c in cat_classes}
    for c, ps in prompts.items():
        for p in ps:
            ntok = len(finder.proc.tokenizer(p.lstrip("-").strip())["input_ids"])
            if ntok > 16:
                print(f"WARNING (>16 tokens): [{c}] '{p}' ({ntok} tokens)")

    cands = finder.find(sub_cache, sub_records, prompts)
    _, raw_per, _ = so.evaluate(sub_records, cands, cat_classes)

    # Filtered evaluation strictly on Search split only
    script_text = (ROOT / "script.py").read_text()
    bench.verify_script_static(script_text)
    fn = so.load_code(script_text, "my_filter")
    srch_local = [k for k, gi in enumerate(cat_idx) if gi in srch_set]
    srch_r = [sub_records[k] for k in srch_local]
    srch_c = [cands[k] for k in srch_local]
    srch_f = so.apply_filter(fn, img_dir, srch_r, srch_c)
    bench.verify_boxes_from_owlv2(srch_r, srch_c, srch_f)
    sf1, sper, _ = so.evaluate(srch_r, srch_f, cat_classes)

    print(f"\n=== WAVE 3 COVERAGE [{args.category}] ===")
    print(f"{'Class':<22} {'FullRawRec':>12} | {'SrchFiltF1':>10} {'TP/FP/FN':>11}")
    print("-" * 62)
    tot_tp, tot_gt = 0, 0
    for c in cat_classes:
        rv = raw_per[c]
        gt = rv["tp"] + rv["fn"]
        tot_tp += rv["tp"]
        tot_gt += gt
        fv = sper[c]
        print(f"{c:<22} {rv['tp']:>2}/{gt:<2} ({rv['r']*100:>5.1f}%) | {fv['f1']:>10.3f} {fv['tp']:>3}/{fv['fp']:<3}/{fv['fn']:<3}")
    print("-" * 62)
    print(f"Total RawRec: {tot_tp}/{tot_gt} ({tot_tp/tot_gt*100:.1f}%)  |  Search FiltF1: {sf1:.4f}\n")


if __name__ == "__main__":
    main()
