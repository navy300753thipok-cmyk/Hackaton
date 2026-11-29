#!/usr/bin/env python3
"""Local evaluation & experiment logging workbench for SIITec Hackathon 2569 Round 1.

Uses the exact official `upstream/siitec_owl.py` math, caches OWLv2 vision features
to disk once (`cache/train_cache.pt`), and reports:
  - Full train Macro F1 (matches Colab round1.ipynb)
  - Stratified 70/30 Search / Validation split F1 (anti-overfitting check)
  - Per-class TP / FP / FN / P / R / F1 AND raw candidate Oracle Recall (pre-filter)
"""
import argparse
import ast
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))

import numpy as np
import torch
import siitec_owl as so

DATA_DIR = ROOT / "data"
CACHE_PATH = ROOT / "cache" / "train_cache.pt"
SPLIT_PATH = ROOT / "experiments" / "split_70_30.json"
LOG_PATH = ROOT / "experiments" / "log.jsonl"

# --- Ironclad Rule Enforcement (see RULES.md) ---
ALLOWED_IMPORTS = {
    "numpy", "np", "cv2", "math", "collections", "itertools",
    "functools", "statistics", "typing",
}
BANNED_CALLS = {
    "open", "exec", "eval", "__import__", "compile", "getattr",
    "globals", "locals", "vars", "breakpoint",
}
BANNED_SUBSTRINGS = ("labels.json", "train_", "siitec_round1_", "hashlib")


class RuleViolationError(RuntimeError):
    pass


def verify_script_static(script_text):
    """Enforce Rules 2 & 3 statically on script.py before execution."""
    for s in BANNED_SUBSTRINGS:
        if s in script_text:
            raise RuleViolationError(f"RULE VIOLATION (Rule 2): banned reference '{s}' found in script.py")

    tree = ast.parse(script_text, filename="script.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    raise RuleViolationError(
                        f"RULE VIOLATION (Rule 2/3): disallowed import '{alias.name}' in script.py"
                    )
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top not in ALLOWED_IMPORTS:
                raise RuleViolationError(
                    f"RULE VIOLATION (Rule 2/3): disallowed import from '{node.module}' in script.py"
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                raise RuleViolationError(
                    f"RULE VIOLATION (Rule 2/3): disallowed call '{node.func.id}()' in script.py"
                )


def _norm_box(box):
    x1, y1, x2, y2 = [float(v) for v in box]
    return (round(min(x1, x2), 3), round(min(y1, y2), 3), round(max(x1, x2), 3), round(max(y1, y2), 3))


def verify_boxes_from_owlv2(records, candidates, found):
    """Enforce Rule 1: every returned box & label must come verbatim from OWLv2 candidates."""
    for r, cand_list, out_list in zip(records, candidates, found):
        allowed = {(d["label"], _norm_box(d["box"])) for d in cand_list}
        for d in out_list:
            key = (d["label"], _norm_box(d["box"]))
            if key not in allowed:
                raise RuleViolationError(
                    f"RULE VIOLATION (Rule 1): box {d} in {r['file']} did not come verbatim from OWLv2!"
                )


def parse_prompts(text, classes):
    prompts, errors, cur = {c: [] for c in classes}, [], None
    for n, raw in enumerate(text.split("\n"), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\[\s*([A-Za-z0-9_]+)\s*\]", line)
        if m:
            cur = m.group(1)
            if cur not in prompts:
                errors.append((n, f"Unknown class {cur}"))
                cur = None
            continue
        if line.startswith("["):
            errors.append((n, "Header must be [class_name]"))
        elif cur is None:
            errors.append((n, "Prompt outside any [class_name]"))
        else:
            prompts[cur].append(line)
    return prompts, errors


def get_or_build_split(records, val_frac=0.30, seed=42):
    """Stratified 70/30 split by primary defect label (or category_ok for normal images)."""
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text())

    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, r in enumerate(records):
        if r["boxes"]:
            key = sorted({b["label"] for b in r["boxes"]})[0]
        else:
            key = f"{r['category']}_ok"
        groups[key].append(i)

    search_idx, val_idx = [], []
    for key in sorted(groups):
        idxs = list(groups[key])
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_frac)))
        val_idx.extend(idxs[:n_val])
        search_idx.extend(idxs[n_val:])

    split = {"seed": seed, "val_frac": val_frac,
             "search": sorted(search_idx), "val": sorted(val_idx)}
    SPLIT_PATH.write_text(json.dumps(split, indent=2))
    return split


def get_finder_and_cache(img_dir, records, force_rebuild=False):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Run vision encoding on MPS if available for speed, then store float32 on CPU
    # so batched_nms and scoring are rock-solid and fast.
    if CACHE_PATH.exists() and not force_rebuild:
        finder = so.Finder(device="cpu")
        cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
        return finder, cache

    enc_device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[setup] Embedding {len(records)} training pictures on {enc_device} (float32)...")
    t0 = time.time()
    finder = so.Finder(device=enc_device)
    cache_dev = finder.embed_pictures(
        img_dir, records, batch=8,
        progress=lambda i, n: print(f"  embedded {i}/{n} ({time.time()-t0:.1f}s)", flush=True)
    )
    cache = {k: v.detach().cpu().float() for k, v in cache_dev.items()}
    torch.save(cache, CACHE_PATH)
    print(f"[setup] Saved vision cache to {CACHE_PATH} in {time.time()-t0:.1f}s")
    # Move finder to CPU for batched_nms compatibility and fast matmul on cached CPU tensors
    finder.device = "cpu"
    finder.dtype = torch.float32
    finder.model = finder.model.to("cpu", torch.float32)
    finder._text = {}
    return finder, cache


def subset_eval(records, detections, classes, indices):
    sub_r = [records[i] for i in indices]
    sub_d = [detections[i] for i in indices]
    return so.evaluate(sub_r, sub_d, classes)


def evaluate_once(finder, cache, img_dir, records, classes, prompts_text, script_text, split):
    verify_script_static(script_text)

    prompts, p_errors = parse_prompts(prompts_text, classes)
    if p_errors:
        raise ValueError(f"Prompt syntax errors: {p_errors}")

    # Check token lengths (OWLv2 truncates at 16 tokens)
    long_prompts = []
    for c, ps in prompts.items():
        for p in ps:
            n_tok = len(finder.proc.tokenizer(p.lstrip("-").strip())["input_ids"])
            if n_tok > 16:
                long_prompts.append((c, p, n_tok))

    t0 = time.time()
    candidates = finder.find(cache, records, prompts)
    t_find = time.time() - t0

    # Oracle recall on raw OWLv2 candidates (before my_filter)
    raw_score, raw_per, _ = so.evaluate(records, candidates, classes)

    fn = so.load_code(script_text, "my_filter")
    t1 = time.time()
    if fn is not None:
        found = so.apply_filter(fn, img_dir, records, candidates)
    else:
        found = so.apply_thresholds(candidates, {c: 0.03 for c in classes})
    t_filter = time.time() - t1

    verify_boxes_from_owlv2(records, candidates, found)

    full_score, full_per, full_marks = so.evaluate(records, found, classes)
    search_score, search_per, _ = subset_eval(records, found, classes, split["search"])
    val_score, val_per, _ = subset_eval(records, found, classes, split["val"])

    # Normal image false-positive rate
    ok_indices = [i for i, r in enumerate(records) if not r["boxes"]]
    ok_fp_imgs = sum(1 for i in ok_indices if len(found[i]) > 0)
    ok_fp_boxes = sum(len(found[i]) for i in ok_indices)

    return {
        "full_f1": full_score,
        "search_f1": search_score,
        "val_f1": val_score,
        "per": full_per,
        "search_per": search_per,
        "val_per": val_per,
        "raw_per": raw_per,
        "ok_total": len(ok_indices),
        "ok_fp_imgs": ok_fp_imgs,
        "ok_fp_boxes": ok_fp_boxes,
        "long_prompts": long_prompts,
        "t_find": t_find,
        "t_filter": t_filter,
        "candidates": candidates,
        "found": found,
        "marks": full_marks,
        "prompts": prompts,
    }


def print_report(res, classes):
    print(f"\n{'='*94}")
    print(
        f"FULL F1: {res['full_f1']:.4f}  |  "
        f"SEARCH(70%): {res['search_f1']:.4f}  |  "
        f"VAL(30%): {res['val_f1']:.4f}  |  "
        f"OK-img FP: {res['ok_fp_imgs']}/{res['ok_total']} ({res['ok_fp_boxes']} boxes)"
    )
    print(f"Timing: find={res['t_find']:.2f}s  filter={res['t_filter']:.2f}s")
    if res["long_prompts"]:
        print(f"WARNING (>16 tokens): {res['long_prompts']}")
    print(f"{'-'*94}")
    print(
        f"{'Class':<22} {'F1':>6} {'Srch':>6} {'Val':>6} | "
        f"{'TP':>3} {'FP':>4} {'FN':>3} {'Prec':>5} {'Rec':>5} | {'RawRec':>8}"
    )
    print(f"{'-'*94}")
    for c in classes:
        v = res["per"][c]
        sv = res["search_per"][c]
        vv = res["val_per"][c]
        rv = res["raw_per"][c]
        gt = v["tp"] + v["fn"]
        raw_tp = rv["tp"]
        print(
            f"{c:<22} {v['f1']:>6.3f} {sv['f1']:>6.3f} {vv['f1']:>6.3f} | "
            f"{v['tp']:>3} {v['fp']:>4} {v['fn']:>3} {v['p']:>5.2f} {v['r']:>5.2f} | "
            f"{raw_tp:>2}/{gt:<2} ({rv['r']*100:>4.0f}%)"
        )
    print(f"{'='*94}\n")


def log_experiment(name, note, prompts_text, script_text, res, classes):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "name": name,
        "note": note,
        "full_f1": round(res["full_f1"], 5),
        "search_f1": round(res["search_f1"], 5),
        "val_f1": round(res["val_f1"], 5),
        "ok_fp_imgs": res["ok_fp_imgs"],
        "ok_fp_boxes": res["ok_fp_boxes"],
        "per_f1": {c: round(res["per"][c]["f1"], 4) for c in classes},
        "per_counts": {
            c: [res["per"][c]["tp"], res["per"][c]["fp"], res["per"][c]["fn"]]
            for c in classes
        },
        "raw_recall": {c: round(res["raw_per"][c]["r"], 4) for c in classes},
        "prompts_sha": hashlib.sha1(prompts_text.encode()).hexdigest()[:8],
        "script_sha": hashlib.sha1(script_text.encode()).hexdigest()[:8],
    }
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[logged] {name} -> {LOG_PATH}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(ROOT / "prompts.txt"))
    ap.add_argument("--script", default=str(ROOT / "script.py"))
    ap.add_argument("--log", default=None, help="Experiment name to append to experiments/log.jsonl")
    ap.add_argument("--note", default="", help="Hypothesis / change description for the log")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--dataset-stats", action="store_true")
    ap.add_argument("--export-team", default=None, help="Export siitec_round1_<team>.json")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    img_dir, records, classes = so.load_set("train", folder=str(DATA_DIR))

    if args.dataset_stats:
        cat_counts = defaultdict(int)
        ok_counts = defaultdict(int)
        cls_imgs = defaultdict(int)
        cls_boxes = defaultdict(int)
        sizes = defaultdict(list)
        for r in records:
            cat_counts[r["category"]] += 1
            if not r["boxes"]:
                ok_counts[r["category"]] += 1
            seen = set()
            for b in r["boxes"]:
                c = b["label"]
                cls_boxes[c] += 1
                seen.add(c)
                x1, y1, x2, y2 = b["box"]
                sizes[c].append(((x2 - x1) * (y2 - y1)) / (r["width"] * r["height"]))
            for c in seen:
                cls_imgs[c] += 1
        print(f"\nDataset: {len(records)} images total")
        for cat in sorted(cat_counts):
            print(f"  category={cat:<10} total={cat_counts[cat]:>3}  ok(normal)={ok_counts[cat]:>2}  defect={cat_counts[cat]-ok_counts[cat]:>2}")
        print("\nPer-class GT boxes & box area ratio (min / median / max):")
        for c in classes:
            arr = np.array(sizes[c])
            print(f"  {c:<22} imgs={cls_imgs[c]:>2}  boxes={cls_boxes[c]:>2}  area={arr.min():.4f} / {np.median(arr):.4f} / {arr.max():.4f}")

    split = get_or_build_split(records)
    finder, cache = get_finder_and_cache(img_dir, records, force_rebuild=args.rebuild_cache)

    prompts_text = Path(args.prompts).read_text()
    script_text = Path(args.script).read_text()
    res = evaluate_once(finder, cache, img_dir, records, classes, prompts_text, script_text, split)
    print_report(res, classes)

    if args.log:
        log_experiment(args.log, args.note, prompts_text, script_text, res, classes)

    if args.export_team:
        out_path = ROOT / f"siitec_round1_{args.export_team}.json"
        payload = so.make_export(args.export_team, res["prompts"], script_text, round(res["full_f1"], 4))
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"[exported] {out_path}")


if __name__ == "__main__":
    main()
