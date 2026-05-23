#!/usr/bin/env python3
"""
Latvian LLM Generation Test Suite
Tests how well models GENERATE correct Latvian language learning content.

Usage:
  python gen_test/run_gen.py --model openai/gpt-4o-mini
  python gen_test/run_gen.py --models top10   # reads top 10 from Belebele results
  python gen_test/run_gen.py --all            # all models in models.json

Results: gen_test/results/<model_slug>.json
Leaderboard: python gen_test/compare.py
"""
import os, sys, json, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# Add parent to path so `gen_test.*` imports resolve correctly
sys.path.insert(0, str(Path(__file__).parent.parent))

BASE_DIR    = Path("/mnt/data/apps/llm-benchmark")
GEN_DIR     = BASE_DIR / "gen_test"
RESULTS_DIR = GEN_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load API key from environment or .env.agent fallback
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not OPENROUTER_API_KEY:
    env_file = Path("/srv/latvian_learning/tilts-system/agent/config/.env.agent")
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                OPENROUTER_API_KEY = line.split("=", 1)[1].strip()

from gen_test.prompts import (
    SYSTEM_TUTOR,
    FILL_BLANK, FILL_BLANK_PROMPT,
    GRAMMAR_ERRORS, GRAMMAR_PROMPT,
    CONVERSATION, CONVERSATION_PROMPT,
    WRITING_SAMPLES, WRITING_PROMPT,
    INSTRUCTION_TESTS,
)
from gen_test.judges import (
    score_fill_blank, score_grammar, score_conversation,
    score_writing, score_instruction,
)


def slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model_id)


def call_model(
    model_id: str,
    prompt: str,
    system: str = SYSTEM_TUTOR,
    max_tokens: int = 400,
) -> str | None:
    """Single call to OpenRouter. Returns stripped content or None on error."""
    import urllib.request, urllib.error

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    is_local = model_id.startswith("local/")
    api_model = model_id[len("local/"):] if is_local else model_id
    base_url  = "http://localhost:8200/v1" if is_local else "https://openrouter.ai/api/v1"

    payload = json.dumps({
        "model": api_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0 if is_local else 0.1,
    }).encode()
    try:
        headers = {"Content-Type": "application/json"}
        if not is_local:
            headers["Authorization"] = f"Bearer {OPENROUTER_API_KEY}"
            headers["HTTP-Referer"] = "https://latvian.shifting-ground.link"
            headers["X-Title"] = "Latvian Gen Test"
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            d = json.loads(resp.read())
            content = d["choices"][0]["message"].get("content")
            return content.strip() if content else None
    except Exception:
        return None


# ── Category runners ───────────────────────────────────────────────────────────

def run_category_fill_blank(model_id: str) -> dict:
    def run_one(item):
        prompt = FILL_BLANK_PROMPT.format(**item)
        response = call_model(model_id, prompt)
        scored = score_fill_blank(response or "", item["word"])
        scored["word"] = item["word"]
        scored["response"] = response
        return scored

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(run_one, item) for item in FILL_BLANK]
        results = [f.result() for f in as_completed(futures)]

    scores = [r["score"] for r in results]
    return {"items": results, "mean_score": round(sum(scores) / len(scores), 3)}


def run_category_grammar(model_id: str) -> dict:
    def run_one(case):
        prompt = GRAMMAR_PROMPT.format(**case)
        response = call_model(
            model_id, prompt,
            system="You are a Latvian language teacher. Return only valid JSON.",
        )
        scored = score_grammar(response or "", case)
        scored["student"] = case["student"]
        scored["response"] = response
        return scored

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(run_one, case) for case in GRAMMAR_ERRORS]
        results = [f.result() for f in as_completed(futures)]

    scores = [r["score"] for r in results]
    return {"items": results, "mean_score": round(sum(scores) / len(scores), 3)}


def run_category_conversation(model_id: str) -> dict:
    def run_one(item):
        prompt = CONVERSATION_PROMPT.format(system=SYSTEM_TUTOR, **item)
        response = call_model(model_id, prompt, system=SYSTEM_TUTOR)
        scored = score_conversation(response or "")
        scored["prompt"] = item["prompt_lv"]
        scored["response"] = response
        return scored

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(run_one, item) for item in CONVERSATION]
        results = [f.result() for f in as_completed(futures)]

    scores = [r["score"] for r in results]
    return {"items": results, "mean_score": round(sum(scores) / len(scores), 3)}


def run_category_writing(model_id: str) -> dict:
    def run_one(case):
        prompt = WRITING_PROMPT.format(**case)
        response = call_model(
            model_id, prompt,
            system="You are a Latvian writing coach. Return only valid JSON.",
        )
        scored = score_writing(response or "", case)
        scored["text"] = case["text"]
        scored["response"] = response
        return scored

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(run_one, case) for case in WRITING_SAMPLES]
        results = [f.result() for f in as_completed(futures)]

    scores = [r["score"] for r in results]
    return {"items": results, "mean_score": round(sum(scores) / len(scores), 3)}


def run_category_instruction(model_id: str) -> dict:
    def run_one(test):
        response = call_model(model_id, test["prompt"], system="", max_tokens=200)
        scored = score_instruction(response or "", test["check"])
        scored["id"] = test["id"]
        scored["response"] = response
        return scored

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(run_one, test) for test in INSTRUCTION_TESTS]
        results = [f.result() for f in as_completed(futures)]

    scores = [r["score"] for r in results]
    return {"items": results, "mean_score": round(sum(scores) / len(scores), 3)}


# Category registry: (key, label, runner, weight)
CATEGORIES = [
    ("fill_blank",   "Fill-in-blank generation", run_category_fill_blank,   0.25),
    ("grammar",      "Grammar explanation",       run_category_grammar,      0.25),
    ("conversation", "A1-A2 conversation",        run_category_conversation, 0.25),
    ("writing",      "Writing correction",        run_category_writing,      0.15),
    ("instruction",  "Instruction following",     run_category_instruction,  0.10),
]


def run_model(model_id: str) -> dict:
    """Run full generation test suite for one model."""
    print(f"\n{'='*55}")
    print(f"Generation test: {model_id}")
    print(f"{'='*55}")
    t0 = datetime.now()

    cat_results = {}
    for key, label, fn, weight in CATEGORIES:
        print(f"  {label}...", flush=True, end="")
        t1 = datetime.now()
        cat_results[key] = fn(model_id)
        elapsed = (datetime.now() - t1).total_seconds()
        print(f" {cat_results[key]['mean_score']:.0%}  [{elapsed:.0f}s]")

    # Weighted composite
    composite = sum(
        cat_results[key]["mean_score"] * weight
        for key, _, _, weight in CATEGORIES
    )

    total_elapsed = (datetime.now() - t0).total_seconds()
    print(f"  -> Composite: {composite:.0%}  [{total_elapsed:.0f}s total]")

    return {
        "model": model_id,
        "composite_score": round(composite, 3),
        "categories": {key: cat_results[key]["mean_score"] for key, _, _, _ in CATEGORIES},
        "details": cat_results,
        "elapsed_s": round(total_elapsed, 1),
        "timestamp": datetime.now().isoformat(),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Latvian LLM generation benchmark"
    )
    parser.add_argument("--model",  help="Single model ID (e.g. openai/gpt-4o-mini)")
    parser.add_argument("--models", help="'top10' = load top 10 from Belebele results")
    parser.add_argument("--all",    action="store_true", help="Run all models in models.json")
    args = parser.parse_args()

    models = []

    if args.model:
        models = [args.model]

    elif args.models == "top10":
        belebele_results = BASE_DIR / "results"
        scored = []
        models_meta = {
            m["id"]: m
            for m in json.loads((BASE_DIR / "models.json").read_text())
        }
        for f in belebele_results.glob("*.json"):
            if "spotcheck" in str(f):
                continue
            try:
                d = json.loads(f.read_text())
                if d.get("score"):
                    mid = d["model"]
                    cost = models_meta.get(mid, {}).get("out_per_m", 0)
                    value = (
                        (d["score"] - 0.70) / cost
                        if cost > 0 and d["score"] > 0.70
                        else 0
                    )
                    scored.append((value, mid))
            except Exception:
                pass
        scored.sort(reverse=True)
        models = [mid for _, mid in scored[:10]]
        print(f"Top 10 by value score: {models}")

    elif args.all:
        models = [
            m["id"]
            for m in json.loads((BASE_DIR / "models.json").read_text())
        ]

    if not models:
        print("Usage: python gen_test/run_gen.py --model MODEL_ID")
        print("       python gen_test/run_gen.py --models top10")
        print("       python gen_test/run_gen.py --all")
        sys.exit(1)

    for mid in models:
        out = RESULTS_DIR / f"{slug(mid)}.json"
        if out.exists():
            print(f"SKIP (done): {mid}")
            continue
        result = run_model(mid)
        out.write_text(json.dumps(result, indent=2))

    print("\nDone. Run: python gen_test/compare.py")


if __name__ == "__main__":
    main()
