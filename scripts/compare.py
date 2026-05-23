#!/usr/bin/env python3
"""
Latvian Belebele Leaderboard with Value Metric
Usage:
  python compare.py           # sort by value (default)
  python compare.py --accuracy # sort by raw accuracy
  python compare.py --pareto   # show Pareto frontier only
"""
import json, sys
from pathlib import Path

RESULTS_DIR = Path("/mnt/data/apps/llm-benchmark/results")
MODELS_FILE  = Path("/mnt/data/apps/llm-benchmark/models.json")

# ── Value metric ──────────────────────────────────────────────────────────────
# Score floor: below this a model isn't useful for Latvian language learning
# (random 4-choice = 25%; 70% = minimum reliable Latvian understanding)
SCORE_FLOOR = 0.70

def value_score(score: float, cost_per_m: float) -> float:
    """
    Accuracy above the useful floor, per dollar per million tokens.
    Higher = better value. Zero if below floor or free (avoid div-by-zero).
    """
    if score is None or score < SCORE_FLOOR or cost_per_m <= 0:
        return 0.0
    return (score - SCORE_FLOOR) / cost_per_m

def tier(v: float) -> str:
    """Letter grade based on value score."""
    if v >= 1.0:  return "S"
    if v >= 0.5:  return "A"
    if v >= 0.2:  return "B"
    if v >= 0.05: return "C"
    if v > 0:     return "D"
    return "—"

# ── Published logprob baselines ───────────────────────────────────────────────
BASELINES = {
    "TildeOpen-30B [logprob]":  {"score": 0.991, "cost": 0,    "source": "TildeOpen paper, 5-shot"},
    "gpt-4o [logprob]":         {"score": 0.940, "cost": 15.0, "source": "First Steps paper"},
    "llama3.1:405b [logprob]":  {"score": 0.920, "cost": 3.0,  "source": "First Steps paper"},
    "gemma2:27b [logprob]":     {"score": 0.910, "cost": 0.65, "source": "First Steps paper"},
    "qwen2.5:72b [logprob]":    {"score": 0.910, "cost": 0.40, "source": "First Steps paper"},
    "gpt-4o-mini [logprob]":    {"score": 0.880, "cost": 0.60, "source": "First Steps paper"},
}

# Spot-check results (our generative eval, 100 samples)
SPOTCHECK = {
    "openai/gpt-4o-mini":                {"score": 0.90, "samples": 100},
    "google/gemma-2-27b-it":             {"score": 0.89, "samples": 100},
    "meta-llama/llama-3.1-70b-instruct": {"score": 0.92, "samples": 100},
    "meta-llama/llama-3.1-8b-instruct":  {"score": 0.79, "samples": 100},
    "qwen/qwen-2.5-72b-instruct":        {"score": 0.91, "samples": 100},
}

# ── Load data ─────────────────────────────────────────────────────────────────
models_meta = {m["id"]: m for m in json.loads(MODELS_FILE.read_text())}

rows = []

# Full-run results
for f in sorted(RESULTS_DIR.glob("*.json")):
    if f.name.startswith("_") or "spotcheck" in str(f):
        continue
    try:
        d = json.loads(f.read_text())
        if isinstance(d, dict) and d.get("score") is not None:
            mid = d["model"]
            cost = models_meta.get(mid, {}).get("out_per_m", 0)
            rows.append({
                "model": mid,
                "score": d["score"],
                "cost": cost,
                "samples": d.get("total") or d.get("limit") or "?",
                "errors": d.get("errors", 0),
                "source": "full run",
            })
    except Exception:
        pass

# Spot-check results for models not yet fully run
for mid, sc in SPOTCHECK.items():
    if not any(r["model"] == mid for r in rows):
        cost = models_meta.get(mid, {}).get("out_per_m", 0)
        rows.append({
            "model": mid,
            "score": sc["score"],
            "cost": cost,
            "samples": sc["samples"],
            "errors": 0,
            "source": "spot-check",
        })

# Published baselines (no value score — cost not from OpenRouter)
baselines = []
for name, b in BASELINES.items():
    v = value_score(b["score"], b["cost"]) if b["cost"] > 0 else None
    baselines.append({
        "model": name,
        "score": b["score"],
        "cost": b["cost"],
        "value": v,
        "tier": tier(v) if v is not None else "pub",
        "samples": "pub",
        "source": b["source"],
    })

# Compute value for our results
for r in rows:
    r["value"] = value_score(r["score"], r["cost"])
    r["tier"]  = tier(r["value"])

# ── Sorting ───────────────────────────────────────────────────────────────────
sort_by_accuracy = "--accuracy" in sys.argv
pareto_only      = "--pareto"   in sys.argv

if sort_by_accuracy:
    rows.sort(key=lambda x: x["score"] or 0, reverse=True)
else:
    rows.sort(key=lambda x: x["value"], reverse=True)

# Pareto filter: keep models where no other model is strictly better on BOTH score and cost
if pareto_only:
    pareto = []
    for r in rows:
        dominated = any(
            other["score"] >= r["score"] and other["cost"] <= r["cost"]
            and (other["score"] > r["score"] or other["cost"] < r["cost"])
            for other in rows if other is not r
        )
        if not dominated:
            pareto.append(r)
    rows = pareto

# ── Print ─────────────────────────────────────────────────────────────────────
sort_label = "accuracy" if sort_by_accuracy else "value score"
print()
print("=" * 90)
print(f"{'Latvian Belebele Leaderboard  (facebook/belebele lvs_Latn, 5-shot generative)':^90}")
print(f"{'Sorted by: ' + sort_label + '  |  Max $8/M output  |  Floor: 70%':^90}")
print("=" * 90)
print(f"\n{'#':<4} {'Model':<45} {'Score':>7} {'$/M':>6} {'Value':>7} {'Tier':>5} {'N':>5}  Notes")
print("-" * 90)

for i, r in enumerate(rows, 1):
    score_str = f"{r['score']:.1%}" if r['score'] else "err"
    cost_str  = f"${r['cost']:.2f}"  if r['cost'] else "free"
    val_str   = f"{r['value']:.3f}"  if r['value'] else "  —"
    note = models_meta.get(r["model"], {}).get("note", "")
    if r["source"] == "spot-check":
        note = (note + " [quick]").strip()
    print(f"{i:<4} {r['model']:<45} {score_str:>7} {cost_str:>6} {val_str:>7} {r['tier']:>5} {str(r['samples']):>5}  {note}")

if baselines:
    print()
    print(f"  {'— Published logprob baselines (not re-tested) —':^80}")
    print(f"  {'Model':<40} {'Score':>7} {'$/M':>6} {'Value':>7} {'Tier':>5}  Source")
    print("  " + "-" * 75)
    for b in sorted(baselines, key=lambda x: x["score"] or 0, reverse=True):
        score_str = f"{b['score']:.1%}"
        cost_str  = f"${b['cost']:.2f}" if b['cost'] else "N/A"
        val_str   = f"{b['value']:.3f}" if b['value'] else "  —"
        print(f"  {b['model']:<40} {score_str:>7} {cost_str:>6} {val_str:>7} {b['tier']:>5}  {b['source']}")

print()
print("Value = (score − 0.70) / cost_per_M_output_tokens")
print("Tier:  S ≥ 1.0  |  A ≥ 0.5  |  B ≥ 0.2  |  C ≥ 0.05  |  D > 0  |  — below floor")
print()
print(f"Our results: {len(rows)} models tested")
print("Flags: [quick] = 100 samples only, run --full for 900")
print()
print("Sort options:  python compare.py --accuracy  |  --pareto")
print()
print("Note: Generative eval via chat API — scores run 10-20% higher than published logprob")
print("      benchmarks for small models (<15B). Large models typically within ±5%.")
print("      See METHODOLOGY.md for full discussion of evaluation differences and known limitations.")
