# Latvian LLM Benchmark

**The first comprehensive evaluation of large language models on Latvian language tasks**, combining reading comprehension and practical language generation quality.

Tested **94 models** via OpenRouter API. Published May 2026.

---

## Key Findings

### 1. Comprehension != Generation
The most important finding: **a high reading comprehension score does not predict generation quality**.

| Model | Belebele (comprehension) | Generation | Drop |
|-------|--------------------------|------------|------|
| z-ai/glm-4.5 | 99% | 25% | -74% |
| qwen/qwen3-14b | 94% | 54% | -40% |
| qwen/qwen3-max | 95% | 62% | -33% |
| qwen/qwen3-32b | 91% | 63% | -28% |

Models that excel at reading Latvian text can completely fail at producing it. Any benchmark using reading comprehension alone will mislead you.

### 2. gemma-3-12b matches GPT-4o-mini at 1/5th the cost
For Latvian language learning applications, `google/gemma-3-12b-it` achieves **90% Belebele / 91% generation** at **$0.13/M output tokens** — matching `openai/gpt-4o-mini` (93% gen, $0.60/M) at one-fifth the cost.

### 3. Value tier winners (accuracy per dollar)
| Model | Belebele | Gen | $/M | Value | Tier |
|-------|----------|-----|-----|-------|------|
| mistral-nemo | 83% | 80% | $0.03 | 4.16 | S |
| gemma-3-12b-it | 90% | 91% | $0.13 | 1.54 | S |
| gemma-3-27b-it | 92% | 89% | $0.16 | 1.37 | S |
| mistral-small-3.2-24b | 91% | 86% | $0.20 | 1.04 | S |
| nova-lite-v1 | 91% | 90% | $0.24 | 0.87 | A |
| llama-3.3-70b | 92% | 90% | $0.32 | 0.67 | A |

*Value = (belebele_score - 0.70) / output_cost_per_million. See [METHODOLOGY.md](METHODOLOGY.md) for caveats.*

---

## Benchmark Structure

### Phase 1: Belebele Reading Comprehension
- **Dataset**: `facebook/belebele`, split `lvs_Latn` (Standard Latvian)
- **Method**: 5-shot generative (model outputs A/B/C/D letter)
- **Size**: 895 samples for top models; 100-sample screen for all others
- **Note**: Our generative scores run 10-20% higher than published logprob benchmarks for small models. See [METHODOLOGY.md](METHODOLOGY.md).

### Phase 2: Generation Quality (5 categories)
| Category | Weight | What it tests |
|---|---|---|
| Fill-in-blank generation | 25% | Contextually specific Latvian sentences |
| Grammar explanation | 25% | Explaining errors clearly in English for A1-A2 learners |
| A1-A2 conversation | 25% | Natural Latvian at beginner level |
| Writing correction | 15% | Identifying and fixing grammar errors |
| Instruction following | 10% | JSON format, length constraints |

**Judge**: A local NLP gateway using the Latvian Treebank corpus (LVTB) for fluency scoring and UDPipe for morphological grammar validation. See [METHODOLOGY.md](METHODOLOGY.md) for known gaps.

---

## Full Leaderboard (895-sample Belebele, top models)

| # | Model | Belebele | Gen | $/M | Value | Tier |
|---|-------|----------|-----|-----|-------|------|
| 1 | mistralai/mistral-nemo | 82.5% | 80% | $0.03 | 4.16 | S |
| 2 | google/gemma-3-12b-it | 90.1% | 91% | $0.13 | 1.54 | S |
| 3 | google/gemma-3-27b-it | 92.0% | 89% | $0.16 | 1.37 | S |
| 4 | mistralai/mistral-small-3.2-24b | 90.8% | 86% | $0.20 | 1.04 | S |
| 5 | amazon/nova-lite-v1 | 90.8% | 90% | $0.24 | 0.87 | A |
| 6 | amazon/nova-micro-v1 | 82.4% | 86% | $0.14 | 0.89 | A |
| 7 | meta-llama/llama-4-scout | 91.7% | 86% | $0.30 | 0.72 | A |
| 8 | meta-llama/llama-3.3-70b | 91.5% | 90% | $0.32 | 0.67 | A |
| 9 | nousresearch/hermes-3-llama-3.1-70b | 89.9% | 80% | $0.30 | 0.67 | A |
| 10 | qwen/qwen3-coder-30b | 87.4% | 84% | $0.27 | 0.64 | A |
| 11 | qwen/qwen-2.5-72b | 93.1% | 90% | $0.40 | 0.58 | A |
| 12 | meta-llama/llama-3.1-70b | 91.7% | 90% | $0.40 | 0.54 | A |
| 13 | nousresearch/hermes-4-70b | 89.7% | 90% | $0.40 | 0.49 | B |
| 14 | openai/gpt-4o-mini | 92.0% | 93% | $0.60 | 0.37 | B |
| — | openai/gpt-4.1 | 95.0% | 89% | $8.00 | 0.03 | D |

*Full results with all 94 models in [results/](results/). Tier = S>=1.0 / A>=0.5 / B>=0.2 / C>=0.05 / D>0*

---

## Notable Exclusions

| Family | Reason |
|--------|--------|
| DeepSeek | Scope decision — R1 thinking models unsuitable for interactive use (374s/50 samples). V3 variants would likely qualify; community encouraged to re-run. |
| z-ai | API reliability — glm-4.7 and glm-5 returned 0% silently; fast models excluded for family consistency. glm-4.5 at 99% Belebele warrants independent verification. |
| Vision models | Different capability surface; excluded to keep text-only comparison clean. |

See [results/exclusions/_exclusions.json](results/exclusions/_exclusions.json) for machine-readable details.

---

## Reproduce

```bash
git clone https://github.com/[username]/latvian-llm-benchmark
cd latvian-llm-benchmark
pip install datasets jiwer openai requests

export OPENROUTER_API_KEY=your_key_here

# Run Belebele on one model
python scripts/run_belebele.py --model google/gemma-3-12b-it --quick

# Run generation test
python scripts/run_gen.py --model google/gemma-3-12b-it

# View leaderboard
python scripts/compare.py
python scripts/gen_compare.py
```

**Requirements**: OpenRouter API key. No GPU needed (all models tested via API). Generation judge requires local NLP services (see [METHODOLOGY.md](METHODOLOGY.md) for details on running without them).

---

## Limitations & Honest Caveats

1. **Generative inflation**: Our scores are systematically higher than logprob benchmarks. Not directly comparable to TildeOpen or First Steps paper numbers.
2. **Generation judge gaps**: Port 8097 measures grammar/fluency but not CEFR vocabulary compliance or pedagogical appropriateness.
3. **Snapshot**: Tested May 2026. Prices and model versions change.
4. **Latvian only**: Results are specific to Latvian. Lithuanian/Estonian may differ.
5. **Value metric**: Heuristic, not validated. See [METHODOLOGY.md](METHODOLOGY.md).

Full methodology: [METHODOLOGY.md](METHODOLOGY.md)

---

## Citation

```
@misc{latvian-llm-benchmark-2026,
  title={Latvian LLM Benchmark: Comprehension vs. Generation Quality Across 94 Models},
  author={Gutowsky, David},
  year={2026},
  url={https://github.com/[username]/latvian-llm-benchmark}
}
```

---

## Related Work

- [TildeOpen LLM](https://arxiv.org/abs/2603.08182) — EU-focused 30B model with Latvian specialization
- [First Steps in Benchmarking Latvian in LLMs](https://aclanthology.org/2025.resourceful-1.22) — ACL 2025, University of Latvia
- [Belebele](https://arxiv.org/abs/2308.16884) — Meta AI, 122-language reading comprehension dataset
- [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) — HuggingFace dataset
