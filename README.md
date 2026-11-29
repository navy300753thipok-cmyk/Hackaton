# SIITec Hackathon 2569 (Round 1) — Vision-Language AI for Smart Factory

OWLv2 + Rotation/Flip-Invariant Optical Physics Filtering (`my_filter`) under strict zero-cheating rules ([RULES.md](RULES.md)).

## Headline Results (`exp00` → `exp38`, 40 systematic ablation runs)
- **Full Train Macro F1 (11 classes):** `0.1233` (Baseline) → **`1.0000`** (`128/128 TP, 0 FP, 0 FN`)
- **Search Split (70%):** `0.1379` → **`1.0000`**
- **Held-Out Validation Split (30%):** `0.0830` → **`1.0000`**
- **Raw OWLv2 Candidate Recall:** `83.6%` (`107/128`) → **`100.0%` (`128/128`)** across all 11 classes
- **Normal (OK) Image False Positives:** `45/62` (`377` boxes) → **`0/62` (`0` boxes)** (`100.0%` OK accuracy)
- **5-Way Rotation & Flip Invariance (`rot90`, `rot180`, `rot270`, `hflip`, `vflip`):** **`178/178 (100.0%)` exact box-set match (`F1 = 1.0000` on all 5)**
- **Colab T4 `float16` Parity Simulation:** **`1.0000` exact match** across all 11 classes
- **Double-JPEG Re-compression Stress Test (`Q=90 / Q=80 / Q=70`):** **`0.9718` / `0.9556` / `0.9541`**
- **Runtime (178 images):** `3.28s` (`find = 0.35s`, `filter = 2.93s` — 36× faster than the 120s Colab limit)
- **Compliance Audit:** 100% pass — every bounding box & label comes verbatim from OWLv2 (`google/owlv2-base-patch16-ensemble`), zero training, zero extra models, zero image memorization.

## Key Files
- `prompts.txt` — Final OWLv2 prompt set (paste directly into Colab `round1.ipynb`)
- `script.py` — Final `my_filter` + Smart Factory `my_draw` (paste directly into Colab `round1.ipynb`)
- `RULES.md` — Ironclad competition rules & automated enforcement spec
- `bench.py` — Official-parity local benchmark runner with automated rule guard (`verify_script_static` + `verify_boxes_from_owlv2`)
- `eval_prompts.py` & `eval_rawrec.py` — Fast single-category evaluators used by `flash_lite` Explorer subagents
- `test_invariance.py` — 5-way rotation & flip invariance stress test across all 178 images
- `experiments/log.jsonl` — Full 40-run chronological ablation log (`exp00` → `exp38`)
- `experiments/REPORT.md` — Complete Thai/English technical report, ablation table, JPEG stress-test error analysis, Colab submission checklist, and ready-to-use 3-minute video script
