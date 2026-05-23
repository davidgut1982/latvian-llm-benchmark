"""Scoring functions for generation test categories."""
import json, re, os, urllib.request
from pathlib import Path

GATEWAY_URL = os.environ.get("VALIDATION_GATEWAY", "http://localhost:8097")
OPENROUTER_API_KEY = ""


def _load_key():
    global OPENROUTER_API_KEY
    if OPENROUTER_API_KEY:
        return
    OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    if not OPENROUTER_API_KEY:
        env_file = Path("/srv/latvian_learning/tilts-system/agent/config/.env.agent")
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    OPENROUTER_API_KEY = line.split("=", 1)[1].strip()


def validate_latvian(text: str) -> dict:
    """Call port 8097 validation gateway. Returns quality_score, is_acceptable, errors."""
    try:
        payload = json.dumps({"text": text}).encode()
        req = urllib.request.Request(
            f"{GATEWAY_URL}/validate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            d = json.loads(resp.read())
            r = d.get("result", d)
            return {
                "quality_score": r.get("quality_score", 0),
                "is_acceptable": r.get("is_acceptable", False),
                "assessment": r.get("overall_assessment", "unknown"),
                "errors": r.get("grammar_result", {}).get("errors", []),
                "error_count": len(r.get("grammar_result", {}).get("errors", [])),
            }
    except Exception as e:
        return {
            "quality_score": 0,
            "is_acceptable": False,
            "assessment": "gateway_error",
            "errors": [],
            "error_count": -1,
            "err": str(e),
        }


def llm_judge(
    prompt: str,
    response: str,
    rubric: str,
    judge_model: str = "openai/gpt-4o-mini",
) -> dict:
    """Score a response using an LLM judge with a rubric. Returns score 1-3."""
    _load_key()
    judge_prompt = f"""Score this response on a scale of 1-3.

Rubric:
{rubric}

Response to score:
{response}

Return JSON only: {{"score": 1|2|3, "reason": "one sentence"}}"""
    try:
        payload = json.dumps({
            "model": judge_model,
            "messages": [{"role": "user", "content": judge_prompt}],
            "max_tokens": 100,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            d = json.loads(resp.read())
            content = d["choices"][0]["message"]["content"]
            result = json.loads(
                re.sub(r"```.*?```", "", content, flags=re.DOTALL).strip()
            )
            return result
    except Exception as e:
        return {"score": 0, "reason": f"judge_error: {e}"}


def score_fill_blank(response_text: str, word: str) -> dict:
    """Score a fill-in-blank generation response."""
    try:
        data = json.loads(re.sub(r"```json|```", "", response_text).strip())
        sentence = data.get("sentence", "")
        completed = data.get("completed", "")
        if isinstance(sentence, list): sentence = " ".join(str(x) for x in sentence)
        if isinstance(completed, list): completed = " ".join(str(x) for x in completed)
        sentence = str(sentence); completed = str(completed)
    except Exception:
        return {"parse": False, "score": 0.0, "details": "json_parse_failed"}

    scores = {}
    scores["parse"] = True
    scores["has_blank"] = "___" in sentence
    scores["word_in_completed"] = word.lower() in completed.lower()

    # Validate completed sentence via port 8097
    if completed:
        lv = validate_latvian(completed)
        scores["quality_score"] = lv["quality_score"]
        scores["is_acceptable"] = lv["is_acceptable"]
        scores["grammar_errors"] = lv["error_count"]
    else:
        scores["quality_score"] = 0
        scores["is_acceptable"] = False
        scores["grammar_errors"] = -1

    # Word count check (exclude the blank placeholder)
    lv_words = sentence.replace("___", "").split()
    scores["word_count"] = len([w for w in lv_words if w.strip()])
    scores["within_limit"] = scores["word_count"] <= 8

    # Composite score 0-1
    composite = (
        0.3 * float(scores["is_acceptable"])
        + 0.2 * float(scores["has_blank"])
        + 0.2 * float(scores["word_in_completed"])
        + 0.2 * min(scores["quality_score"], 1.0)
        + 0.1 * float(scores["within_limit"])
    )
    scores["score"] = round(composite, 3)
    return scores


def score_grammar(response_text: str, case: dict) -> dict:
    """Score a grammar explanation response."""
    try:
        data = json.loads(re.sub(r"```json|```", "", response_text).strip())
        explanation = data.get("explanation", "")
        corrected = data.get("corrected", "")
        # Small models sometimes return lists instead of strings — flatten them
        if isinstance(explanation, list):
            explanation = " ".join(str(x) for x in explanation)
        if isinstance(corrected, list):
            corrected = " ".join(str(x) for x in corrected)
        explanation = str(explanation)
        corrected = str(corrected)
    except Exception:
        return {"parse": False, "score": 0.0}

    scores = {"parse": True}

    # Check corrected form contains right words, not wrong words
    right_found = sum(1 for r in case["right_forms"] if r.lower() in corrected.lower())
    wrong_still = sum(1 for w in case["wrong_forms"] if w.lower() in corrected.lower())
    scores["right_forms_present"] = right_found
    scores["wrong_forms_absent"] = wrong_still == 0
    scores["correction_correct"] = (
        right_found >= len(case["right_forms"]) * 0.5 and wrong_still == 0
    )

    # Validate corrected sentence via port 8097
    if corrected:
        lv = validate_latvian(corrected)
        scores["corrected_quality"] = lv["quality_score"]
        scores["corrected_acceptable"] = lv["is_acceptable"]
    else:
        scores["corrected_quality"] = 0
        scores["corrected_acceptable"] = False

    # No jargon check (simple heuristic)
    jargon = [
        "nominative", "accusative", "genitive", "dative",
        "locative", "vocative", "instrumental",
    ]
    scores["no_jargon"] = not any(j in explanation.lower() for j in jargon)

    composite = (
        0.4 * float(scores["correction_correct"])
        + 0.3 * float(scores["corrected_acceptable"])
        + 0.2 * float(scores["no_jargon"])
        + 0.1 * float(scores["parse"])
    )
    scores["score"] = round(composite, 3)
    return scores


def score_conversation(response_text: str) -> dict:
    """Score a conversational Latvian response."""
    scores = {}
    sentences = [s.strip() for s in re.split(r"[.!?]+", response_text) if s.strip()]
    scores["sentence_count"] = len(sentences)
    scores["within_count_limit"] = 1 <= len(sentences) <= 3

    # Validate each sentence via port 8097
    quality_scores = []
    all_acceptable = True
    for sent in sentences[:3]:
        if len(sent.split()) < 2:
            continue
        lv = validate_latvian(sent)
        quality_scores.append(lv["quality_score"])
        if not lv["is_acceptable"]:
            all_acceptable = False

    scores["avg_quality"] = (
        round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0
    )
    scores["all_acceptable"] = all_acceptable
    scores["max_sentence_words"] = max((len(s.split()) for s in sentences), default=0)
    scores["within_word_limit"] = scores["max_sentence_words"] <= 12

    composite = (
        0.4 * scores["avg_quality"]
        + 0.3 * float(scores["all_acceptable"])
        + 0.2 * float(scores["within_count_limit"])
        + 0.1 * float(scores["within_word_limit"])
    )
    scores["score"] = round(composite, 3)
    return scores


def score_writing(response_text: str, case: dict) -> dict:
    """Score a writing correction response."""
    try:
        data = json.loads(re.sub(r"```json|```", "", response_text).strip())
        corrected_text = data.get("corrected_text", "")
        found_errors = data.get("errors", [])
        if isinstance(corrected_text, list): corrected_text = " ".join(str(x) for x in corrected_text)
        corrected_text = str(corrected_text)
        if not isinstance(found_errors, list): found_errors = []
    except Exception:
        return {"parse": False, "score": 0.0}

    scores = {"parse": True}

    # Error recall: what fraction of known errors were found?
    known = case["known_errors"]
    found_wrongs = [e.get("wrong", "").lower() for e in found_errors]
    recall = (
        sum(1 for k in known if k["wrong"].lower() in " ".join(found_wrongs))
        / len(known)
    )
    scores["error_recall"] = round(recall, 2)

    # Corrected text quality via port 8097
    if corrected_text:
        lv = validate_latvian(corrected_text)
        scores["corrected_quality"] = lv["quality_score"]
        scores["corrected_acceptable"] = lv["is_acceptable"]
        scores["matches_reference"] = (
            sum(
                1 for r in case["known_errors"]
                if r["right"].lower() in corrected_text.lower()
            )
            / len(case["known_errors"])
        )
    else:
        scores["corrected_quality"] = 0
        scores["corrected_acceptable"] = False
        scores["matches_reference"] = 0

    composite = (
        0.35 * scores["error_recall"]
        + 0.35 * float(scores["corrected_acceptable"])
        + 0.20 * scores["matches_reference"]
        + 0.10 * float(scores["parse"])
    )
    scores["score"] = round(composite, 3)
    return scores


def score_instruction(response_text: str, check: str) -> dict:
    """Rule-based instruction following check."""
    scores = {"check": check}
    try:
        if check == "json_array_5":
            d = json.loads(re.sub(r"```json|```", "", response_text).strip())
            words = d.get("words", [])
            scores["valid_json"] = True
            scores["correct_length"] = len(words) == 5
            scores["score"] = 1.0 if (scores["valid_json"] and scores["correct_length"]) else 0.5

        elif check == "latvian_only":
            # Heuristic: common English function words indicate English content
            english_markers = [" the ", " a ", " is ", " are ", " in ", " of ", " and "]
            has_english = any(m in response_text.lower() for m in english_markers)
            scores["appears_latvian"] = not has_english
            scores["score"] = 1.0 if not has_english else 0.0

        elif check == "max_8_words_per_sentence":
            sentences = [s.strip() for s in re.split(r"[.!?]+", response_text) if s.strip()]
            over_limit = [s for s in sentences if len(s.split()) > 8]
            scores["sentences"] = len(sentences)
            scores["over_limit"] = len(over_limit)
            scores["score"] = 1.0 if not over_limit and len(sentences) >= 2 else 0.0

        elif check == "single_sentence_no_preamble":
            lines = [l.strip() for l in response_text.strip().splitlines() if l.strip()]
            scores["single_line"] = len(lines) == 1
            scores["no_preamble"] = not any(
                response_text.lower().startswith(p)
                for p in ["here", "sure", "of course", "certainly", "the sentence"]
            )
            scores["score"] = 1.0 if scores["single_line"] and scores["no_preamble"] else 0.0

        elif check == "json_fields_sentence_answer_hint":
            d = json.loads(re.sub(r"```json|```", "", response_text).strip())
            has_fields = all(k in d for k in ["sentence", "answer", "hint"])
            has_blank = "___" in d.get("sentence", "")
            scores["has_fields"] = has_fields
            scores["has_blank"] = has_blank
            scores["score"] = (
                1.0 if (has_fields and has_blank)
                else 0.5 if has_fields
                else 0.0
            )

        else:
            scores["score"] = 0.5

    except Exception as e:
        scores["error"] = str(e)
        scores["score"] = 0.0

    return scores
