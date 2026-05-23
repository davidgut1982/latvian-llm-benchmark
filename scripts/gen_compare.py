#!/usr/bin/env python3
"""Generation test leaderboard — composite + per-category scores."""
import json, sys
from pathlib import Path

GEN_DIR     = Path("/mnt/data/apps/llm-benchmark/gen_test")
RESULTS_DIR = GEN_DIR / "results"
BELEBELE    = Path("/mnt/data/apps/llm-benchmark/results")
MODELS_FILE = Path("/mnt/data/apps/llm-benchmark/models.json")

models_meta = {m["id"]: m for m in json.loads(MODELS_FILE.read_text())}

rows = []
for f in RESULTS_DIR.glob("*.json"):
    try:
        d = json.loads(f.read_text())
        mid = d["model"]
        cost = models_meta.get(mid, {}).get("out_per_m", 0)

        # Load Belebele score if available
        belebele_score = None
        bf = BELEBELE / f"{f.stem}.json"
        if bf.exists():
            bd = json.loads(bf.read_text())
            belebele_score = bd.get("score")

        rows.append({
            "model":     mid,
            "gen_score": d["composite_score"],
            "belebele":  belebele_score,
            "cats":      d["categories"],
            "cost":      cost,
        })
    except Exception as e:
        print(f"Warning: {f.name}: {e}")

rows.sort(key=lambda x: x["gen_score"], reverse=True)

CATS       = ["fill_blank", "grammar", "conversation", "writing", "instruction"]
CAT_LABELS = ["Fill-blank", "Grammar", "Convo", "Writing", "Instr"]

print("\n" + "=" * 110)
print(f"{'Latvian Generation Test Leaderboard':^110}")
print(f"{'Judges: port 8097 (Latvian quality) + rule-based':^110}")
print("=" * 110)
print(
    f"\n{'#':<4} {'Model':<42} {'Gen':>6} {'Belebele':>9} {'$/M':>6}  "
    + "  ".join(f"{l:>8}" for l in CAT_LABELS)
)
print("-" * 110)

for i, r in enumerate(rows, 1):
    gen_str  = f"{r['gen_score']:.0%}"
    bel_str  = f"{r['belebele']:.0%}" if r["belebele"] else "  —"
    cost_str = f"${r['cost']:.2f}"    if r["cost"]     else "  —"
    cat_strs = "  ".join(
        f"{r['cats'].get(c, 0):.0%}".rjust(8) for c in CATS
    )
    print(f"{i:<4} {r['model']:<42} {gen_str:>6} {bel_str:>9} {cost_str:>6}  {cat_strs}")

print()
print(
    "Gen = weighted composite: "
    "fill_blank×0.25 + grammar×0.25 + convo×0.25 + writing×0.15 + instr×0.10"
)
print(f"\n{len(rows)} models tested")
