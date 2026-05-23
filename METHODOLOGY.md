# Benchmark Methodology

## Overview

This benchmark evaluates LLMs on Latvian language tasks across two dimensions:
1. **Comprehension** — Belebele multiple-choice reading comprehension (facebook/belebele, lvs_Latn)
2. **Generation** — Custom 5-category suite measuring production of correct Latvian language learning content

---

## Phase 1: Belebele Comprehension

### Dataset
- **Source**: `facebook/belebele`, split `lvs_Latn` (Standard Latvian)
- **Size**: 900 questions (full run), 100 questions (screening pass)
- **Format**: Multiple-choice reading comprehension, 4 options, passages from FLORES-200
- **Language**: Latvian (ISO 639-3: lvs)

### Evaluation Method
We use **5-shot generative evaluation**: the model receives 5 example question–answer pairs, then must output a single letter (A, B, C, or D) for the test question. This is implemented as a chat completions API call via OpenRouter.

### ⚠️ Important: Generative vs. Logprob Evaluation
Published benchmarks (TildeOpen paper arXiv:2603.08182; First Steps paper ACL 2025) use **logprob evaluation** via lm-evaluation-harness on locally-hosted models. Our approach differs in a known, systematic way:

- **Large models (>30B parameters)**: generative scores typically within ±5% of logprob scores
- **Small instruction-tuned models (<15B)**: generative scores run **10–20% higher** than logprob scores. These models have been fine-tuned to follow "output A/B/C/D" instructions, which inflates their generative accuracy relative to what logprob evaluation would show.

**Our scores are NOT directly comparable to published logprob benchmarks without adjustment.** We publish our raw generative scores alongside the known systematic direction of difference. Relative rankings between models tested under identical conditions in this benchmark remain valid.

Spot-check validation against 6 models with published logprob scores showed:
- 3/6 within ±5% (gpt-4o-mini, gemma-2-27b, qwen-2.5-72b)
- 3/6 exceeded ±5% (llama-3.1-70b +5%, llama-3.1-8b +16%, qwen2.5-coder-32b -9%)

The coder variant mismatch (we tested qwen2.5-coder vs. paper's general qwen2.5) explains one discrepancy. The 8b inflation is consistent with the known small-model effect.

### Reproducibility
All evaluations call `https://openrouter.ai/api/v1/chat/completions` with:
- `temperature: 0.0` (deterministic)
- `max_tokens: 16` (except thinking models)
- 10 concurrent requests per model
- Same 5 fixed shots for all models (samples 0–4 of the dataset)

---

## Phase 2: Generation Test

### Categories and Weights
| Category | Weight | N prompts | What it measures |
|---|---|---|---|
| Fill-in-blank generation | 25% | 10 | Contextually specific Latvian sentences |
| Grammar explanation | 25% | 6 | Explaining errors clearly in English for A1-A2 learners |
| A1-A2 conversation | 25% | 8 | Generating natural Latvian at beginner level |
| Writing correction | 15% | 5 | Identifying and fixing grammar errors |
| Instruction following | 10% | 5 | JSON format, language constraints, length limits |

### Judges
**Primary judge: Port 8097 (comprehensive-validation-gateway)**
A local NLP pipeline using:
- Fluency gate: FAISS cosine similarity against 17,769 LVTB corpus sentences
- Grammar gate: UDPipe morphological analysis with 13 Latvian grammar rules

This judge measures **grammatical correctness and fluency** against the Latvian Treebank corpus.

**Known gaps in the generation judge:**
- Does not measure CEFR A1-A2 vocabulary compliance
- Does not measure pedagogical appropriateness of explanations
- Does not measure communicative accuracy (meaning conveyed correctly)
- Grammar explanation quality uses a correctness check + heuristic jargon detection, not human expert ratings

These gaps mean generation scores measure a necessary but not sufficient set of conditions for language teaching quality. We publish category-level breakdowns so readers can weight dimensions appropriate to their use case.

---

## Value Metric

```
value_score = (belebele_accuracy - 0.70) / output_cost_per_million_tokens
```

**Interpretation**: Accuracy above a useful threshold, per dollar of API cost.

**Caveats (this is a heuristic, not a validated metric):**
- The 0.70 floor is a practical judgment: 4-choice random baseline is 25%; models below 70% showed unreliable Latvian understanding in our testing. No published study directly links this threshold to language learning utility.
- The cost normalization assumes output tokens dominate cost. For models with high input/output price asymmetry this may mis-rank.
- The floor subtraction creates non-linear effects: a model at 0.71 and one at 0.99 both clear the floor but the numerator difference is 28×. We recommend treating tier labels (S/A/B/C) as the primary signal rather than precise value scores.
- Value scores reflect OpenRouter pricing at time of testing (May 2026). Prices change.

We welcome community proposals for improved value metrics.

---

## Model Selection and Exclusions

### Screening pass (100 samples)
All models meeting basic criteria (≤$8/M output, chat completions API) were screened on 100 Belebele samples. See `results/` for all screening scores.

### 900-sample extended run criteria
Models must satisfy all of:
- ≥80% on 100-sample screen
- S or A value tier (value_score ≥ 0.50)
- ≤30s wall clock for 100 samples at 10 concurrency
- Not a vision/multimodal model (different capability surface, not evaluated here)

### Specific exclusions

**DeepSeek models**: DeepSeek-R1 family uses extended chain-of-thought ("thinking") architecture that produces high-quality outputs at 5–15× higher latency than standard models. At 10 concurrent requests, R1 took 374s for 50 samples. While DeepSeek V3 variants were faster (9–15s), we excluded the entire family for consistency. DeepSeek V3 variants scored 86–91% on the 100-sample screen and would likely qualify on merit; their exclusion is a scope decision, not a quality judgment. We encourage the community to re-run them.

**z-ai models**: Two z-ai models (glm-4.7, glm-5) returned 0% accuracy scores with no API errors — consistent with silent data corruption or model unavailability behind the OpenRouter routing layer. z-ai/glm-4-32b (88%, 13s) and z-ai/glm-4.5 (99%, 13s) appeared to work correctly but were excluded for family consistency given the reliability evidence. The 99% score from glm-4.5 is notably high and warrants independent verification by the community.

**Vision/multimodal models** (e.g., qwen3-vl): These models have different capability surfaces and are evaluated under different conditions by the provider. Including them alongside pure text models conflates two different model categories.

---

## Limitations

1. **Single evaluator (OpenRouter)**: All API models are accessed through one routing provider. Routing instability or provider-side caching could affect results.
2. **Snapshot pricing**: Value scores use prices as of May 2026. Rankings will shift as prices change.
3. **Generative inflation**: Small model scores are inflated relative to logprob benchmarks. The 19-model 900-sample list was selected using the inflated 100-sample scores, which may have admitted models that would score below 80% under logprob evaluation.
4. **Generation judge coverage**: Port 8097 does not cover CEFR compliance, semantic coherence beyond sentence level, or pedagogical quality.
5. **Latvian only**: Results are specific to Latvian. Baltic language neighbors (Lithuanian, Estonian) may show different model rankings.
6. **Community reproduction**: Models tested through OpenRouter may differ from the same models accessed through their native APIs due to routing, quantization, or version differences.

---

## Reproducibility

All benchmark scripts, model lists, and results are published. To reproduce:
```bash
git clone https://github.com/[repo]
cd latvian-llm-benchmark
pip install -r requirements.txt
export OPENROUTER_API_KEY=...
python run_belebele.py --model google/gemma-3-12b-it
python gen_test/run_gen.py --model google/gemma-3-12b-it
python compare.py
```
