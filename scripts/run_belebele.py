#!/usr/bin/env python3
"""
Latvian LLM Benchmark: Belebele lvs_Latn (5-shot generative)
Calls OpenRouter directly — no lm-eval dependency.

Method: 5-shot A/B/C/D generative evaluation
Dataset: facebook/belebele, lvs_Latn split (900 questions)
Methodology: matches TildeOpen-30B paper approach

Learnings from spot-check validation:
  - Large models (>30B): generative ≈ logprob-based scores ±2-5%
  - Small models (<15B): generative runs ~10-20% HIGHER than logprob scores
    (instruction-tuned models follow "output A/B/C/D" better than logprob predicts)
  - qwen2.5-coder-32b ≠ qwen2.5-32b — use general variant for fair comparison

Usage:
  python run_belebele.py                         # all models in models.json
  python run_belebele.py --model openai/gpt-4o-mini
  python run_belebele.py --quick                 # 100 samples (screening)
  python run_belebele.py --from qwen/qwen3-32b   # resume from model
  python run_belebele.py --force                 # re-run completed models

Results: results/<model_slug>.json
Leaderboard: python compare.py
"""
import os, sys, json, re, time, argparse
from pathlib import Path
from datetime import datetime

BASE_DIR = Path("/mnt/data/apps/llm-benchmark")
RESULTS_DIR = BASE_DIR / "results"
MODELS_FILE = BASE_DIR / "models.json"

# Load API key
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not OPENROUTER_API_KEY:
    env_file = Path("/srv/latvian_learning/tilts-system/agent/config/.env.agent")
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                OPENROUTER_API_KEY = line.split("=", 1)[1].strip()
                break

if not OPENROUTER_API_KEY:
    print("ERROR: OPENROUTER_API_KEY not set. Add to environment or .env.agent")
    sys.exit(1)


def slug(model_id: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_-]', '_', model_id)


def already_done(model_id: str) -> bool:
    f = RESULTS_DIR / f"{slug(model_id)}.json"
    if not f.exists():
        return False
    try:
        d = json.loads(f.read_text())
        return d.get("score") is not None
    except Exception:
        return False


_belebele_cache = None

def load_belebele(n_samples: int = 905):
    """Load and cache Belebele Latvian dataset."""
    global _belebele_cache
    if _belebele_cache is not None:
        return _belebele_cache[:n_samples]
    from datasets import load_dataset
    print("Loading Belebele lvs_Latn...", flush=True)
    ds = load_dataset("facebook/belebele", "lvs_Latn", split="test")
    _belebele_cache = list(ds)
    print(f"  {len(_belebele_cache)} samples loaded", flush=True)
    return _belebele_cache[:n_samples]


def format_question(sample: dict) -> tuple[str, str]:
    """Format one sample as MC question text + correct letter."""
    passage = sample["flores_passage"]
    question = sample["question"]
    choices = [sample["mc_answer1"], sample["mc_answer2"],
               sample["mc_answer3"], sample["mc_answer4"]]
    correct = "ABCD"[int(sample["correct_answer_num"]) - 1]
    text = f"Passage: {passage}\nQuestion: {question}\n"
    for letter, choice in zip("ABCD", choices):
        text += f"{letter}. {choice}\n"
    return text, correct


def build_prompt(shots: list, test_sample: dict, disable_thinking: bool = False) -> list:
    """Build 5-shot chat messages."""
    system = (
        "You are answering multiple-choice reading comprehension questions. "
        "Read the passage and question, then respond with ONLY the letter "
        "of the correct answer: A, B, C, or D. Nothing else."
    )
    # /no_think disables Qwen3 chain-of-thought (faster, no <think> tags)
    if disable_thinking:
        system += " /no_think"
    messages = [{"role": "system", "content": system}]
    for shot in shots:
        q_text, correct = format_question(shot)
        messages.append({"role": "user",      "content": q_text})
        messages.append({"role": "assistant", "content": correct})
    q_text, _ = format_question(test_sample)
    messages.append({"role": "user", "content": q_text})
    return messages


# Models that use extended thinking — need more tokens + thinking disabled
THINKING_MODELS = ("qwen3", "deepseek-r1", "qwq", "thinking")

# Local self-hosted models — route to localhost instead of OpenRouter
LOCAL_BASE_URL = "http://localhost:8200/v1"
LOCAL_PREFIX   = "local/"

def call_openrouter(model_id: str, messages: list, retries: int = 3) -> str | None:
    """Call OpenRouter (or local llama-server) chat completions."""
    import urllib.request, urllib.error

    is_local   = model_id.startswith(LOCAL_PREFIX)
    is_thinking = any(t in model_id.lower() for t in THINKING_MODELS)
    is_r1      = "deepseek-r1" in model_id.lower() or "qwq" in model_id.lower()

    # Local models: strip prefix, use localhost, allow more tokens for full answers
    api_model = model_id[len(LOCAL_PREFIX):] if is_local else model_id
    base_url  = LOCAL_BASE_URL if is_local else "https://openrouter.ai/api/v1"

    request_body = {
        "model": api_model,   # stripped of local/ prefix for local server
        "messages": messages,
        "max_tokens": 64 if is_local else (2048 if is_r1 else (512 if is_thinking else 16)),
        "temperature": 0.0,
    }
    # Disable Qwen3 thinking via OpenRouter param (belt + suspenders with /no_think)
    if "qwen3" in model_id.lower():
        request_body["enable_thinking"] = False

    payload = json.dumps(request_body).encode()
    for attempt in range(retries):
        try:
            headers = {"Content-Type": "application/json"}
            if not is_local:
                headers["Authorization"] = f"Bearer {OPENROUTER_API_KEY}"
                headers["HTTP-Referer"] = "https://latvian.shifting-ground.link"
                headers["X-Title"] = "Latvian LLM Benchmark"
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=payload,
                headers=headers,
                method="POST",
            )
            timeout = 180 if is_r1 else (60 if is_thinking else 30)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
                content = data["choices"][0]["message"].get("content")
                return content.strip() if content else None
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:200]
            if e.code == 429:
                time.sleep(2 ** attempt)
            elif attempt == 0:
                # Log first-attempt non-429 errors so we know what failed
                print(f"  [API {e.code}] {body}", flush=True)
                return None
            else:
                return None
        except Exception as e:
            if attempt == 0:
                print(f"  [ERR] {e}", flush=True)
            time.sleep(1)
    return None


def parse_answer(response: str) -> str | None:
    if not response:
        return None
    # Strip thinking tags (Qwen3, DeepSeek-R1, etc.)
    clean = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
    if not clean:
        clean = response  # fall back to full response if stripping left nothing
    m = re.match(r'^([ABCD])', clean.strip().upper())
    if m:
        return m.group(1)
    m = re.search(r'\b([ABCD])\b', clean.upper())
    return m.group(1) if m else None


CONCURRENCY = 10  # parallel API requests per model

def run_model(model_id: str, all_samples: list, limit: int = None) -> dict:
    """Evaluate one model with concurrent requests. Returns result dict with score."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    shots = all_samples[:5]
    test_samples = all_samples[5:5 + limit] if limit else all_samples[5:]

    is_thinking = any(t in model_id.lower() for t in THINKING_MODELS)
    disable_thinking = "qwen3" in model_id.lower()

    correct = errors = 0
    results_by_idx = {}
    t0 = datetime.now()
    aborted = False

    def evaluate_one(i: int, sample: dict):
        messages = build_prompt(shots, sample, disable_thinking=disable_thinking)
        _, expected = format_question(sample)
        response = call_openrouter(model_id, messages)
        predicted = parse_answer(response)
        return i, predicted, expected

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {pool.submit(evaluate_one, i, s): i
                   for i, s in enumerate(test_samples)}
        done_count = 0
        for fut in as_completed(futures):
            i, predicted, expected = fut.result()
            results_by_idx[i] = (predicted, expected)
            done_count += 1

            if predicted is None:
                errors += 1
            elif predicted == expected:
                correct += 1

            # Early bail if first 10 completed are all errors
            if done_count == 10 and errors == 10:
                print(f"  [SKIP] 10/10 errors — model unavailable on OpenRouter", flush=True)
                aborted = True
                pool.shutdown(wait=False, cancel_futures=True)
                break

            if done_count % 25 == 0:
                valid = done_count - errors
                acc = correct / valid if valid else 0
                elapsed = (datetime.now() - t0).total_seconds()
                print(f"  {done_count}/{len(test_samples)} | {acc:.0%} | errors:{errors} | {elapsed:.0f}s",
                      flush=True)

    elapsed = (datetime.now() - t0).total_seconds()
    valid = len(test_samples) - errors
    score = correct / valid if valid > 0 else None

    return {
        "model": model_id,
        "score": score,
        "correct": correct,
        "total": len(test_samples),
        "errors": errors,
        "elapsed_s": round(elapsed, 1),
        "limit": limit or len(test_samples),
        "method": "5-shot generative A/B/C/D",
        "dataset": "facebook/belebele lvs_Latn",
        "timestamp": datetime.now().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description="Latvian Belebele LLM benchmark")
    parser.add_argument("--model",   help="Run a single model ID")
    parser.add_argument("--quick",   action="store_true", help="100 samples (screening)")
    parser.add_argument("--from",    dest="from_model",   help="Resume from this model")
    parser.add_argument("--force",   action="store_true", help="Re-run completed models")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    limit = 100 if args.quick else None

    models = json.loads(MODELS_FILE.read_text())

    if args.model:
        matched = [m for m in models if m["id"] == args.model]
        models = matched if matched else [{"id": args.model, "out_per_m": 0.0}]

    if args.from_model:
        ids = [m["id"] for m in models]
        if args.from_model in ids:
            models = models[ids.index(args.from_model):]

    # Pre-load dataset once for all models
    all_samples = load_belebele(n_samples=5 + (limit or 900))

    print(f"\n{'='*60}")
    print(f"Latvian Belebele Benchmark ({limit or 900} samples, 5-shot)")
    print(f"Models to run: {len([m for m in models if not already_done(m['id']) or args.force])}")
    print(f"{'='*60}\n")

    for m in models:
        mid = m["id"]
        if already_done(mid) and not args.force:
            print(f"SKIP (done): {mid}")
            continue

        print(f"\nModel: {mid}  (${m.get('out_per_m', 0):.2f}/M out)")
        result = run_model(mid, all_samples, limit=limit)

        score_str = f"{result['score']:.1%}" if result['score'] else "ERROR"
        print(f"→ {score_str}  [{result['elapsed_s']:.0f}s]  {result['correct']}/{result['total']} correct")

        # Save result
        out = RESULTS_DIR / f"{slug(mid)}.json"
        out.write_text(json.dumps(result, indent=2))

    print("\nDone. Run: python compare.py")


if __name__ == "__main__":
    main()
