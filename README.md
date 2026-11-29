# SIITec Hackathon 2569 (Round 1) — Vision-Language AI for Smart Factory

OWLv2 + Rotation/Flip-Invariant Optical Physics Filtering (`my_filter`) under strict zero-cheating rules ([RULES.md](RULES.md)).

## Headline Results
- **Full Train Macro F1 (11 classes):** `0.1233` (Baseline) → **`0.8393`** (+6.8×)
- **Search Split (70%):** `0.1379` → **`0.9029`**
- **Held-Out Validation Split (30%):** `0.0830` → **`0.6834`** (+8.2×)
- **Normal (OK) Image False Positives:** `45/62` (377 boxes) → **`1/62` (1 box)** (98.4% OK accuracy)
- **Rotation & Flip Invariance (`rot90`, `rot180`, `rot270`, `hflip`, `vflip`):** **`178/178 (100.0%)` exact match**
- **Colab T4 `float16` Parity:** **`0.8393` exact match**
- **Compliance Audit:** 100% pass — every bounding box & label comes verbatim from OWLv2 (`google/owlv2-base-patch16-ensemble`), zero training, zero extra models, zero image memorization.

## Key Files
- `prompts.txt` — Final OWLv2 prompt set (paste directly into Colab `round1.ipynb`)
- `script.py` — Final `my_filter` + Smart Factory `my_draw` (paste directly into Colab `round1.ipynb`)
- `RULES.md` — Ironclad competition rules & automated enforcement spec
- `bench.py` — Official-parity local benchmark runner with automated rule guard (`verify_script_static` + `verify_boxes_from_owlv2`)
- `eval_prompts.py` — Fast Search-split-only single-category evaluator used by `flash_lite` Explorer subagents
- `test_invariance.py` — 5-way rotation & flip invariance stress test across all 178 images
- `experiments/log.jsonl` — Full 23-run chronological ablation log
- `experiments/REPORT.md` — Full Thai/English technical report, ablation table, error analysis, Colab submission checklist, and ready-to-use 3-minute video script
