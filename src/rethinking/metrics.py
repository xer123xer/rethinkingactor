from __future__ import annotations

from collections import defaultdict
import json
import os
import re
import urllib.error
import urllib.request
from fractions import Fraction


FINAL_PATTERNS = [
    re.compile(r"final\s*answer\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"####\s*(.+)"),
]
FINAL_CHOICE_PATTERNS = [
    re.compile(r"(?:final\s*answer|answer)\s*:\s*(?:option\s*)?\(?([A-D])\)?\b", re.IGNORECASE),
    re.compile(r"(?:the\s+correct\s+answer\s+is|correct\s+option\s+is|correct\s+choice\s+is)\s*(?:option\s*)?\(?([A-D])\)?\b", re.IGNORECASE),
    re.compile(r"\boption\s+([A-D])\b", re.IGNORECASE),
]
BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
BOXED_AT_END_RE = re.compile(r"\\boxed\{([^}]+)\}\s*$")
ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
LATEX_TEXT_RE = re.compile(r"\\text\{([^}]*)\}")
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?")
CHOICE_RE = re.compile(r"^[A-D]$", re.IGNORECASE)
GENERIC_XML_TAG_RE = re.compile(r"</?[A-Za-z_][A-Za-z0-9_:-]*>")
STEP_LINE_RE = re.compile(
    r"(?mi)^\s*(?:step\s*\d+|\d+[\)\.:]|first\b|second\b|third\b|then\b|next\b|finally\b|[\*\-\+]\s+\S)"
)
TRANSITION_RE = re.compile(r"\b(first|second|third|then|next|finally)\b", re.IGNORECASE)
VERIFY_RE = re.compile(r"\b(check|verify|double-check|recheck|confirm|sanity check|plug back)\b", re.IGNORECASE)
CORRECTION_RE = re.compile(r"\b(mistake|wrong|correct that|instead|recompute|recalculate|fix)\b", re.IGNORECASE)
BACKTRACK_RE = re.compile(
    r"\b(wait|hold on|that seems wrong|that can't be right|instead|recompute|recalculate|try again|start over|switch approaches|another way|alternatively)\b",
    re.IGNORECASE,
)
REFLECTION_RE = re.compile(
    r"\b(wait|hold on|let me check|check|verify|double-check|recheck|confirm|sanity check|think again|rethink|reconsider|alternatively|another way|another approach|another method|instead|seems wrong|that can't be right)\b",
    re.IGNORECASE,
)
EQUATION_RE = re.compile(r"(?:\d+\s*[-+*/=]\s*\d+|=\s*[-+]?\d+(?:\.\d+)?)")
INTERMEDIATE_VALUE_RE = re.compile(
    r"\b(total|remaining|left|cost|sum|difference|product|quotient|each|per|after|before|now|rate)\b",
    re.IGNORECASE,
)
FORMAT_MARKER_RE = re.compile(r"(?mi)^\s*(?:[\*\-\+]\s+\S|\d+[\)\.:])")
EXAMPLE_TEST_RE = re.compile(r"\b(example|for instance|for example|suppose|try|test case|plug in|check with)\b", re.IGNORECASE)
DEDUCTION_RE = re.compile(
    r"\b(calculate|compute|total|remaining|sum|difference|product|divide|multiply|add|subtract|therefore|thus|so)\b",
    re.IGNORECASE,
)
REFLECTION_TAG_RE = re.compile(r"<reflection>\s*(.*?)\s*</reflection>", re.IGNORECASE | re.DOTALL)
UNIT_RE = re.compile(
    r"\b(points?|miles?|dollars?|calories?|degrees?|bowls?|books?|hours?|days?|weeks?|months?|years?|wpm)\b",
    re.IGNORECASE,
)


def normalize_generated_text(text: str) -> str:
    normalized = text.replace("Ċ", "\n").replace("Ġ", " ")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n[ \t]+", "\n", normalized)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def strip_tag_markup(text: str) -> str:
    return GENERIC_XML_TAG_RE.sub("", normalize_generated_text(text)).strip()


def final_boxed_answer_span(text: str) -> tuple[int, int] | None:
    text = normalize_generated_text(text)
    match = BOXED_AT_END_RE.search(text)
    if not match:
        return None
    return match.start(), match.end()


def ends_with_boxed_answer(text: str) -> bool:
    return final_boxed_answer_span(text) is not None


def tagged_span_map(text: str, labels: list[str]) -> dict[str, list[dict[str, int | str]]]:
    text = normalize_generated_text(text)
    spans: dict[str, list[dict[str, int | str]]] = defaultdict(list)
    for raw_label in labels:
        label = str(raw_label).strip()
        if not label:
            continue
        pattern = re.compile(
            rf"<{re.escape(label)}>(.*?)</{re.escape(label)}>",
            re.IGNORECASE | re.DOTALL,
        )
        for match in pattern.finditer(text):
            inner = match.group(1)
            stripped = inner.strip()
            if not stripped:
                continue
            trim_left = len(inner) - len(inner.lstrip())
            trim_right = len(inner.rstrip())
            start = match.start(1) + trim_left
            end = match.start(1) + trim_right
            spans[label].append(
                {
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "full_start": match.start(),
                    "full_end": match.end(),
                }
            )
    return dict(spans)


def response_step_spans(text: str) -> list[dict[str, int | str]]:
    text = normalize_generated_text(text)
    steps: list[dict[str, int | str]] = []
    offset = 0
    step_index = 0
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        line_start = offset
        offset += len(raw_line)
        if not stripped or stripped.lower() in {"<reflection>", "</reflection>"}:
            continue
        local_start = raw_line.find(stripped)
        if local_start < 0:
            continue
        start = line_start + local_start
        end = start + len(stripped)
        steps.append({"index": step_index, "start": start, "end": end, "text": stripped})
        step_index += 1
    return steps


def _unwrap_answer_text(text: str) -> str:
    text = normalize_generated_text(text)
    text = ANSWER_TAG_RE.sub(lambda match: f" {match.group(1).strip()} ", text)
    text = LATEX_TEXT_RE.sub(lambda match: f" {match.group(1).strip()} ", text)
    text = BOXED_RE.sub(lambda match: f" {match.group(1).strip()} ", text)
    text = text.replace("\\(", " ").replace("\\)", " ")
    text = text.replace("\\[", " ").replace("\\]", " ")
    text = text.replace("\\$", "$")
    text = text.replace("**", " ").replace("__", " ").replace("`", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_numeric_text(text: str) -> str:
    text = _unwrap_answer_text(text)
    text = text.replace("$", " ")
    text = text.replace(",", "")
    text = UNIT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_candidate_from_segment(text: str) -> str:
    segment = _unwrap_answer_text(text)
    if not segment:
        return ""
    boxed = BOXED_RE.findall(segment)
    if boxed:
        return boxed[-1].strip()
    tagged = ANSWER_TAG_RE.findall(segment)
    if tagged:
        segment = tagged[-1].strip()
    numeric_text = _clean_numeric_text(segment)
    numeric_candidates = NUMBER_RE.findall(numeric_text)
    if len(numeric_candidates) == 1:
        return numeric_candidates[0]
    lines = [line.strip(" *-_:`") for line in segment.splitlines() if line.strip(" *-_:`")]
    for line in lines:
        numeric_line = _clean_numeric_text(line)
        line_candidates = NUMBER_RE.findall(numeric_line)
        if len(line_candidates) == 1:
            return line_candidates[0]
        if line:
            return line
    return segment.strip(" *-_:`")


def _expects_choice_answer(gold_answer: str | None = None, metadata: dict | None = None) -> bool:
    if metadata:
        if str(metadata.get("question_format", "")).lower() == "multiple_choice":
            return True
        choices = metadata.get("choices")
        if isinstance(choices, list) and choices:
            return True
    return bool(gold_answer and CHOICE_RE.fullmatch(str(gold_answer).strip()))


def _choice_texts(metadata: dict | None) -> dict[str, str]:
    if not metadata:
        return {}
    choices = metadata.get("choices", [])
    result: dict[str, str] = {}
    if isinstance(choices, list):
        for item in choices:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label", "")).strip().upper()
            text = str(item.get("text", "")).strip()
            if CHOICE_RE.fullmatch(label) and text:
                result[label] = text
    return result


def _extract_choice_from_text(text: str, metadata: dict | None = None) -> str:
    stripped = normalize_generated_text(text).strip()
    boxed = BOXED_RE.findall(stripped)
    for candidate in reversed(boxed):
        cleaned = _unwrap_answer_text(candidate).strip().upper()
        if CHOICE_RE.fullmatch(cleaned):
            return cleaned
    tagged = ANSWER_TAG_RE.findall(stripped)
    for candidate in reversed(tagged):
        cleaned = _unwrap_answer_text(candidate).strip().upper()
        if CHOICE_RE.fullmatch(cleaned):
            return cleaned
    for pattern in FINAL_CHOICE_PATTERNS:
        matches = list(pattern.finditer(stripped))
        if matches:
            return matches[-1].group(1).upper()
    lines = [line.strip(" *-_:`()[]{}") for line in stripped.splitlines() if line.strip()]
    if lines:
        last = lines[-1].upper()
        if CHOICE_RE.fullmatch(last):
            return last

    choice_texts = _choice_texts(metadata)
    if choice_texts:
        normalized_text = _normalize_text(stripped)
        for label, option_text in choice_texts.items():
            normalized_option = _normalize_text(option_text)
            if normalized_option and (
                normalized_text == normalized_option
                or normalized_text.endswith(normalized_option)
            ):
                return label
    return ""


def extract_final_answer(text: str, gold_answer: str | None = None, metadata: dict | None = None) -> str:
    text = normalize_generated_text(text)
    stripped = text.strip()
    if _expects_choice_answer(gold_answer=gold_answer, metadata=metadata):
        choice = _extract_choice_from_text(stripped, metadata=metadata)
        if choice:
            return choice
    boxed = BOXED_RE.findall(_unwrap_answer_text(stripped))
    if boxed:
        return boxed[-1].strip()
    for pattern in FINAL_PATTERNS:
        matches = list(pattern.finditer(stripped))
        if not matches:
            continue
        match = matches[-1]
        candidate = _extract_candidate_from_segment(match.group(1))
        if candidate:
            return candidate
        tail_candidate = _extract_candidate_from_segment(stripped[match.end():])
        if tail_candidate:
            return tail_candidate
    tagged = ANSWER_TAG_RE.findall(stripped)
    if tagged:
        candidate = _extract_candidate_from_segment(tagged[-1])
        if candidate:
            return candidate
    numbers = NUMBER_RE.findall(_clean_numeric_text(stripped))
    if numbers:
        return numbers[-1]
    lines = [line.strip(" *-_:`") for line in _unwrap_answer_text(stripped).splitlines() if line.strip(" *-_:`")]
    return lines[-1] if lines else ""


def _is_ambiguous_answer_candidate(candidate: str) -> bool:
    candidate = _unwrap_answer_text(candidate)
    if not candidate:
        return True

    numeric_text = _clean_numeric_text(candidate)
    numeric_candidates = NUMBER_RE.findall(numeric_text)
    if not numeric_candidates:
        return True
    if len(numeric_candidates) > 1:
        return True

    if len(candidate) > 48:
        return True

    if re.search(r"[A-Za-z]", candidate):
        stripped = UNIT_RE.sub(" ", candidate)
        stripped = re.sub(r"final\s*answer\s*:?", " ", stripped, flags=re.IGNORECASE)
        stripped = ANSWER_TAG_RE.sub(" ", stripped)
        stripped = LATEX_TEXT_RE.sub(" ", stripped)
        stripped = re.sub(NUMBER_RE, " ", stripped)
        stripped = re.sub(r"[\s$,:;()\[\]{}*_.!?\-\\/]+", " ", stripped).strip()
        if stripped:
            return True
    return False


def _should_use_supervision(text: str, extracted: str) -> bool:
    text = normalize_generated_text(text)
    stripped = text.strip()
    if not extracted.strip():
        return True
    if _is_ambiguous_answer_candidate(extracted):
        return True
    if re.search(r"final\s*answer\s*:", stripped, re.IGNORECASE) and _is_ambiguous_answer_candidate(extracted):
        return True
    return False


def _deepseek_extract_answer(text: str, api_key: str) -> str:
    """Call DeepSeek chat API to extract the final numeric answer from model output."""
    text = normalize_generated_text(text)
    prompt = (
        "Extract only the final numerical answer from the following model response. "
        "Return just the number (integer or decimal), nothing else. "
        "If there is no clear numerical answer, return an empty string.\n\n"
        f"Response:\n{text}"
    )
    payload = json.dumps({
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.deepseek.com/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        return result["choices"][0]["message"]["content"].strip()
    except Exception:
        return ""


def extract_final_answer_supervised(
    text: str,
    api_key: str | None = None,
    gold_answer: str | None = None,
    metadata: dict | None = None,
) -> str:
    """Extract final answer; fall back to DeepSeek API supervision when regex is uncertain.

    Uses the env var DEEPSEEK_API_KEY if api_key is not provided.
    If no key is available, behaves identically to extract_final_answer().
    """
    extracted = extract_final_answer(text, gold_answer=gold_answer, metadata=metadata)
    if _expects_choice_answer(gold_answer=gold_answer, metadata=metadata):
        return extracted
    if not _should_use_supervision(text, extracted):
        return extracted

    # Uncertain — try API supervision
    key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    if key:
        result = _deepseek_extract_answer(text, key)
        if result:
            return result

    # Final fallback: plain regex
    return extracted



def _normalize_text(text: str) -> str:
    lowered = _unwrap_answer_text(text).lower().strip()
    lowered = lowered.replace("final answer:", "").replace("answer:", "")
    lowered = UNIT_RE.sub(" ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^\w./-]+", "", lowered)
    return lowered



def _parse_number(text: str) -> float | None:
    candidate = _clean_numeric_text(text)
    if not candidate:
        return None
    direct = candidate.strip()
    numeric_candidates = NUMBER_RE.findall(direct)
    if len(numeric_candidates) == 1:
        direct = numeric_candidates[0]
    try:
        if "/" in direct and direct.count("/") == 1 and "." not in direct:
            return float(Fraction(direct))
        return float(direct)
    except (ValueError, ZeroDivisionError):
        return None



def answers_match(predicted: str, gold: str, metadata: dict | None = None) -> bool:
    if _expects_choice_answer(gold_answer=gold, metadata=metadata):
        predicted_choice = _extract_choice_from_text(predicted, metadata=metadata)
        gold_choice = str(gold).strip().upper()
        if predicted_choice and predicted_choice == gold_choice:
            return True
        choice_texts = _choice_texts(metadata)
        if gold_choice in choice_texts:
            predicted_normalized = _normalize_text(predicted)
            gold_text = _normalize_text(choice_texts[gold_choice])
            if predicted_normalized == gold_text or predicted_normalized.endswith(gold_text):
                return True
        return _normalize_text(predicted) == _normalize_text(gold_choice)

    pred_num = _parse_number(predicted)
    gold_num = _parse_number(gold)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) < 1e-6
    return _normalize_text(predicted) == _normalize_text(gold)



def response_features(text: str) -> dict[str, int | bool | float]:
    text = normalize_generated_text(text)
    stripped = text.strip()
    words = stripped.split()
    step_hits = len(STEP_LINE_RE.findall(stripped))
    step_hits = max(step_hits, len(TRANSITION_RE.findall(stripped)))
    verification_hits = len(VERIFY_RE.findall(stripped))
    correction_hits = len(CORRECTION_RE.findall(stripped))
    equation_hits = len(EQUATION_RE.findall(stripped))
    intermediate_value_hits = len(INTERMEDIATE_VALUE_RE.findall(stripped))
    format_marker_hits = len(FORMAT_MARKER_RE.findall(stripped))
    reflection_keyword_hits = len(REFLECTION_RE.findall(stripped))
    backtracking_keyword_hits = len(BACKTRACK_RE.findall(stripped))
    reasoning_trace_score = step_hits + equation_hits + verification_hits + correction_hits
    format_style_score = float(step_hits + format_marker_hits)
    cot_presence = bool(step_hits >= 2 or verification_hits > 0 or correction_hits > 0)
    has_final_answer = bool(
        re.search(r"final\s+answer\s*:", stripped, re.IGNORECASE)
        or BOXED_RE.search(stripped)
    )
    return {
        "output_length_words": len(words),
        "step_count": step_hits,
        "verification_hits": verification_hits,
        "self_correction_hits": correction_hits,
        "equation_hits": equation_hits,
        "intermediate_value_hits": intermediate_value_hits,
        "format_marker_hits": format_marker_hits,
        "reflection_keyword_hits": reflection_keyword_hits,
        "backtracking_keyword_hits": backtracking_keyword_hits,
        "keyword_signal_hits": reflection_keyword_hits + backtracking_keyword_hits + verification_hits + correction_hits,
        "reasoning_trace_score": reasoning_trace_score,
        "format_style_score": format_style_score,
        "cot_presence": cot_presence,
        "has_final_answer": has_final_answer,
        "has_intermediate_equations": equation_hits > 0,
        "has_named_intermediate_values": intermediate_value_hits > 0,
        "reaches_consistent_subresults": bool((equation_hits > 0 or step_hits >= 2) and has_final_answer),
        "has_keyword_signal": bool(reflection_keyword_hits or backtracking_keyword_hits or verification_hits or correction_hits),
    }


def reasoning_behavior_spans(text: str) -> dict[str, list[dict[str, int | str]]]:
    text = normalize_generated_text(text)
    spans: dict[str, list[dict[str, int | str]]] = defaultdict(list)
    tagged_reflections: list[tuple[int, int, str]] = []
    for match in REFLECTION_TAG_RE.finditer(text):
        inner = match.group(1)
        inner_start = match.start(1)
        inner_end = match.end(1)
        stripped = inner.strip()
        if not stripped:
            continue
        trim_left = len(inner) - len(inner.lstrip())
        trim_right = len(inner.rstrip())
        start = inner_start + trim_left
        end = inner_start + trim_right
        tagged_reflections.append((start, end, stripped))
        spans["reflection"].append({"start": start, "end": end, "text": stripped})

    def in_tagged_reflection(start: int, end: int) -> bool:
        for reflection_start, reflection_end, _ in tagged_reflections:
            if start < reflection_end and end > reflection_start:
                return True
        return False

    for step in response_step_spans(text):
        stripped = str(step["text"])
        start = int(step["start"])
        end = int(step["end"])
        step_index = int(step["index"])

        labels: list[str] = []
        tagged_reflection = in_tagged_reflection(start, end)
        is_reflection = bool(
            tagged_reflection
            or REFLECTION_RE.search(stripped)
            or VERIFY_RE.search(stripped)
            or CORRECTION_RE.search(stripped)
        )
        is_example = bool(EXAMPLE_TEST_RE.search(stripped))
        is_deduction = bool(EQUATION_RE.search(stripped) or DEDUCTION_RE.search(stripped))
        is_step_like = bool(STEP_LINE_RE.search(stripped) or TRANSITION_RE.search(stripped) or is_deduction)

        if is_reflection and not tagged_reflection:
            labels.append("reflection")
        if VERIFY_RE.search(stripped):
            labels.append("verification")
        if BACKTRACK_RE.search(stripped) or CORRECTION_RE.search(stripped):
            labels.append("backtracking")
        if is_example:
            labels.append("example_testing")
        if is_deduction:
            labels.append("deduction")
        if is_step_like and not is_reflection:
            labels.append("nonreflection")
        if not labels:
            continue
        for label in labels:
            spans[label].append({"start": start, "end": end, "text": stripped, "step_index": step_index})
    return dict(spans)
