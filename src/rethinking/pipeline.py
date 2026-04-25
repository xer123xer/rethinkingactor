from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from rethinking.annotator import MOCK_KEYWORDS, build_annotator
from rethinking.config import ExperimentConfig
from rethinking.dispatcher_lm import train_dispatcher_lm_router_online
from rethinking.generators import build_generator
from rethinking.io_utils import append_jsonl, read_json, read_jsonl, write_json, write_jsonl
from rethinking.metrics import (
    answers_match,
    ends_with_boxed_answer,
    extract_final_answer_supervised,
    final_boxed_answer_span,
    normalize_generated_text,
    response_features,
    strip_tag_markup,
)
from rethinking.model_backends import InjectionSpec, build_model_backend
from rethinking.prompts import DEFAULT_TAG_LABELS, TAG_LABEL_GUIDANCE
from rethinking.sae import load_sae
from rethinking.schemas import (
    LabelVectorRecord,
    PredictionRecord,
    QuestionRecord,
    TaggedTrajectoryRecord,
    TaggedVectorArtifact,
)
from rethinking.vector_math import l2_norm, mean, scale, sparse_vector, sub


def _resolve_api_key(config: ExperimentConfig) -> str | None:
    import os as _os
    if config.generator.api_key:
        return config.generator.api_key
    if config.generator.api_key_env:
        value = _os.environ.get(config.generator.api_key_env)
        if value:
            return value
    return None


def _load_questions(path: str) -> list[QuestionRecord]:
    return [QuestionRecord.from_dict(item) for item in read_jsonl(path)]


def _load_tagged_trajectories(path: str) -> list[TaggedTrajectoryRecord]:
    rows: list[TaggedTrajectoryRecord] = []
    for payload in read_jsonl(path):
        if "tagged_spans" in payload:
            rows.append(TaggedTrajectoryRecord.from_dict(payload))
    return rows


def _jsonl_exists_with_rows(path: str | None) -> bool:
    if not path:
        return False
    candidate = Path(path).expanduser()
    return candidate.exists() and candidate.stat().st_size > 0


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_status(config: ExperimentConfig, stage: str, state: str, **details: Any) -> None:
    if not config.paths.status_path:
        return
    write_json(
        config.paths.status_path,
        {
            "experiment_name": config.experiment_name,
            "config_path": config.config_path,
            "stage": stage,
            "state": state,
            "updated_at_utc": _utc_timestamp(),
            "details": details,
        },
    )


def _resolved_tag_labels(config: ExperimentConfig) -> list[str]:
    labels = [str(label).strip() for label in (config.vector.tag_labels or DEFAULT_TAG_LABELS) if str(label).strip()]
    return labels or list(DEFAULT_TAG_LABELS)


def _resolved_layer_index(config: ExperimentConfig) -> int:
    if config.vector.layer_indices:
        return int(config.vector.layer_indices[0])
    return int(config.model_backend.layer_index)


def _trajectory_sampling_params(config: ExperimentConfig, sample_index: int) -> dict[str, float | int]:
    return {
        "sample_index": sample_index,
        "temperature": config.generator.temperature,
        "top_p": config.generator.top_p,
        "seed": config.generator.seed + sample_index,
    }


def _trajectory_path(config: ExperimentConfig) -> str:
    if config.paths.trajectory_path:
        return config.paths.trajectory_path
    vector_path = Path(config.paths.vector_path)
    return str(vector_path.with_name(f"{vector_path.stem}_trajectories.jsonl"))


def _request_question(question: QuestionRecord, tag_labels: list[str]) -> QuestionRecord:
    return replace(question, metadata={**question.metadata, "tag_labels": list(tag_labels)})


def _trajectory_cache_signature(
    question: QuestionRecord,
    config: ExperimentConfig,
    sample_index: int,
) -> str:
    tag_labels = _resolved_tag_labels(config)
    payload = {
        "prompt_version": 2,  # direct + post-hoc annotator
        "question": {
            "id": question.id,
            "question": question.question,
            "gold_answer": question.gold_answer,
            "task_bucket": question.task_bucket,
        },
        "tag_labels": tag_labels,
        # guidance 文案参与签名;改描述后旧 cache 自动失效。
        "tag_label_guidance": {label: TAG_LABEL_GUIDANCE.get(label, "") for label in tag_labels},
        "mock_keywords": {label: MOCK_KEYWORDS.get(label, []) for label in tag_labels},
        "generator": {
            "kind": config.generator.kind,
            "model": config.generator.model,
            "api_base": config.generator.api_base,
            "temperature": config.generator.temperature,
            "top_p": config.generator.top_p,
            "seed": config.generator.seed,
            # 采集统一走 direct,response_mode 不再进签名
            "generation_mode": "direct",
        },
        "sample_index": int(sample_index),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _sorted_nonempty_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    cleaned = sorted((max(0, start), max(0, end)) for start, end in ranges if end > start)
    merged: list[tuple[int, int]] = []
    for start, end in cleaned:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _available_ranges(text_length: int, blocked_ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    available: list[tuple[int, int]] = []
    cursor = 0
    for start, end in _sorted_nonempty_ranges(blocked_ranges):
        if start > cursor:
            available.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < text_length:
        available.append((cursor, text_length))
    return available


def _trim_range(text: str, start: int, end: int) -> tuple[int, int] | None:
    if end <= start:
        return None
    snippet = text[start:end]
    stripped = snippet.strip()
    if not stripped or "<" in stripped or ">" in stripped:
        return None
    trim_left = len(snippet) - len(snippet.lstrip())
    trim_right = len(snippet.rstrip())
    final_start = start + trim_left
    final_end = start + trim_right
    if final_end <= final_start:
        return None
    return final_start, final_end


def _pick_subrange(
    interval_start: int,
    interval_end: int,
    target_length: int,
    rng: random.Random,
) -> tuple[int, int]:
    """在 [interval_start, interval_end) 内挑一段长度接近 target_length 的子区间。"""
    span = interval_end - interval_start
    length = min(max(1, target_length), span)
    slack = span - length
    offset = rng.randint(0, slack) if slack > 0 else 0
    return interval_start + offset, interval_start + offset + length


def _build_negative_pool(trajectories: list[TaggedTrajectoryRecord]) -> list[list[tuple[int, int]]]:
    pool: list[list[tuple[int, int]]] = []
    for trajectory in trajectories:
        blocked: list[tuple[int, int]] = []
        for spans in trajectory.tagged_spans.values():
            for span in spans:
                blocked.append((int(span.get("full_start", span["start"])), int(span.get("full_end", span["end"]))))
        boxed = final_boxed_answer_span(trajectory.response)
        if boxed is not None:
            blocked.append(boxed)
        pool.append(_available_ranges(len(trajectory.response), blocked))
    return pool


def _sample_negative_from_trajectory(
    trajectory: TaggedTrajectoryRecord,
    question_text: str,
    available: list[tuple[int, int]],
    target_length: int,
    tolerance: int,
    rng: random.Random,
) -> dict[str, Any] | None:
    if not available:
        return None
    min_length = max(1, target_length - max(0, tolerance))
    usable = [(s, e) for s, e in available if e - s >= min_length]
    if not usable:
        # 所有区间都短于 min_length:退而求其次选最长区间,长度至少 3 字符(过滤纯换行/标点)。
        longest = max(available, key=lambda pair: pair[1] - pair[0])
        if longest[1] - longest[0] < 3:
            return None
        usable = [longest]
    rng.shuffle(usable)
    for interval_start, interval_end in usable:
        raw_start, raw_end = _pick_subrange(interval_start, interval_end, target_length, rng)
        trimmed = _trim_range(trajectory.response, raw_start, raw_end)
        if trimmed is None:
            continue
        final_start, final_end = trimmed
        return {
            "negative_start": int(final_start),
            "negative_end": int(final_end),
            "negative_text": trajectory.response[final_start:final_end],
            "negative_response": trajectory.response,
            "negative_question": question_text,
        }
    return None


def _attach_cross_sample_negatives(
    trajectories: list[TaggedTrajectoryRecord],
    questions: list[QuestionRecord],
    tolerance: int,
    seed: int,
) -> None:
    """跨样本采集 negative span:优先从其他 trajectory 的未覆盖区间采,
    若全失败则回退到同一 trajectory 内部未覆盖区间。"""
    if not trajectories:
        return
    pool = _build_negative_pool(trajectories)
    rng = random.Random(int(seed) or 0)
    question_texts = [question.question for question in questions]
    for self_index, trajectory in enumerate(trajectories):
        other_indices = [index for index in range(len(trajectories)) if index != self_index]
        for label, spans in trajectory.tagged_spans.items():
            for span_index, span in enumerate(spans):
                target_length = max(1, int(span["end"]) - int(span["start"]))
                span["span_index"] = span_index
                order = list(other_indices)
                rng.shuffle(order)
                chosen: dict[str, Any] | None = None
                for other in order:
                    chosen = _sample_negative_from_trajectory(
                        trajectories[other],
                        question_texts[other],
                        pool[other],
                        target_length,
                        tolerance,
                        rng,
                    )
                    if chosen is not None:
                        break
                if chosen is None:
                    # 同样本兜底
                    chosen = _sample_negative_from_trajectory(
                        trajectory,
                        question_texts[self_index],
                        pool[self_index],
                        target_length,
                        tolerance,
                        rng,
                    )
                if chosen is None:
                    span["negative_start"] = None
                    span["negative_end"] = None
                    span["negative_text"] = None
                    span["negative_response"] = None
                    span["negative_question"] = None
                else:
                    span.update(chosen)


def _build_trajectory_from_response(
    question: QuestionRecord,
    response: str,
    sample_index: int,
    config: ExperimentConfig,
    annotator,
    tag_labels: list[str],
) -> TaggedTrajectoryRecord:
    normalized_response = normalize_generated_text(response)
    raw_spans = annotator.annotate(normalized_response, tag_labels)
    tagged_spans: dict[str, list[dict[str, Any]]] = {label: [] for label in tag_labels}
    for label, spans in (raw_spans or {}).items():
        if label not in tagged_spans:
            continue
        for span in spans:
            enriched = dict(span)
            enriched.setdefault("full_start", int(enriched["start"]))
            enriched.setdefault("full_end", int(enriched["end"]))
            enriched.setdefault("text", normalized_response[int(enriched["start"]):int(enriched["end"])])
            tagged_spans[label].append(enriched)
    format_errors: list[str] = []
    if config.vector.require_boxed_final_answer and not ends_with_boxed_answer(normalized_response):
        format_errors.append("missing_boxed_final_answer")
    if not any(tagged_spans.values()):
        format_errors.append("no_tagged_spans")
    return TaggedTrajectoryRecord(
        id=f"{question.id}::direct::{sample_index}",
        response=normalized_response,
        format_valid=not format_errors,
        tagged_spans=tagged_spans,
        cache_signature=_trajectory_cache_signature(question, config, sample_index),
    )


def generate_tagged_trajectories(config: ExperimentConfig) -> list[TaggedTrajectoryRecord]:
    questions = _load_questions(config.paths.tuning_question_path)
    tag_labels = _resolved_tag_labels(config)
    generator = build_generator(config.generator)
    annotator = build_annotator(config)
    trajectory_path = _trajectory_path(config)
    existing_by_id: dict[str, TaggedTrajectoryRecord] = {}
    if _jsonl_exists_with_rows(trajectory_path):
        for trajectory in _load_tagged_trajectories(trajectory_path):
            existing_by_id[trajectory.id] = trajectory

    samples_per_question = max(1, int(config.generator.samples_per_question))
    total_expected = len(questions) * samples_per_question
    completed_count = 0
    _write_status(
        config,
        "generate_tagged_trajectories",
        "running",
        question_count=len(questions),
        samples_per_question=samples_per_question,
        completed_trajectories=completed_count,
        total_expected_trajectories=total_expected,
        tag_labels=tag_labels,
    )

    # Phase 1:生成 direct response,调用 annotator 打 tag(未附 negative)
    interim: list[tuple[TaggedTrajectoryRecord, QuestionRecord]] = []
    for question in questions:
        for sample_index in range(samples_per_question):
            trajectory_id = f"{question.id}::direct::{sample_index}"
            expected_signature = _trajectory_cache_signature(question, config, sample_index)
            existing = existing_by_id.get(trajectory_id)
            if existing is not None and existing.cache_signature == expected_signature:
                interim.append((existing, question))
                completed_count += 1
                if completed_count % 10 == 0 or completed_count == total_expected:
                    _write_status(
                        config,
                        "generate_tagged_trajectories",
                        "running",
                        question_count=len(questions),
                        samples_per_question=samples_per_question,
                        completed_trajectories=completed_count,
                        total_expected_trajectories=total_expected,
                        tag_labels=tag_labels,
                        trajectory_path=trajectory_path,
                    )
                continue
            sampling_params = _trajectory_sampling_params(config, sample_index)
            response = generator.generate(question, "direct", sampling_params)
            trajectory = _build_trajectory_from_response(
                question, response, sample_index, config, annotator, tag_labels,
            )
            interim.append((trajectory, question))
            existing_by_id[trajectory.id] = trajectory
            append_jsonl(trajectory_path, [trajectory.to_dict()])
            completed_count += 1
            _write_status(
                config,
                "generate_tagged_trajectories",
                "running",
                question_count=len(questions),
                samples_per_question=samples_per_question,
                completed_trajectories=completed_count,
                total_expected_trajectories=total_expected,
                tag_labels=tag_labels,
                trajectory_path=trajectory_path,
            )

    # Phase 2:跨样本补 negative span
    _write_status(
        config,
        "generate_tagged_trajectories",
        "running",
        question_count=len(questions),
        samples_per_question=samples_per_question,
        completed_trajectories=completed_count,
        total_expected_trajectories=total_expected,
        tag_labels=tag_labels,
        trajectory_path=trajectory_path,
        phase="attach_cross_sample_negatives",
    )
    trajectories = [trajectory for trajectory, _ in interim]
    ordered_questions = [question for _, question in interim]
    _attach_cross_sample_negatives(
        trajectories,
        ordered_questions,
        int(config.vector.span_window_tolerance),
        int(config.generator.seed),
    )

    trajectories.sort(key=lambda item: item.id)
    write_jsonl(trajectory_path, [trajectory.to_dict() for trajectory in trajectories])
    _write_status(
        config,
        "generate_tagged_trajectories",
        "completed",
        trajectory_count=len(trajectories),
        trajectory_path=trajectory_path,
    )
    return trajectories

def _hidden_for_span(
    response: str,
    prompt_text: str,
    start: int,
    end: int,
    model_backend,
    layer_index: int,
) -> list[float]:
    return model_backend.hidden_state_for_text(
        response,
        layer_index=layer_index,
        anchor_strategy="span_mean",
        token_span_policy="span_mean",
        char_span=(start, end),
        prompt_text=prompt_text,
    )


_TOKEN_RE = re.compile(r"\S+")


def _token_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def _unique_nonempty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = str(value).strip()
        key = normalized.lower()
        if not normalized or key in seen:
            continue
        seen.add(key)
        result.append(normalized)
    return result


def _label_keywords(config: ExperimentConfig, label: str) -> list[str]:
    configured = getattr(config.vector, "label_keywords", {}) or {}
    raw = configured.get(label) if isinstance(configured, dict) else None
    if isinstance(raw, str):
        values = [raw]
    elif raw:
        values = [str(item) for item in raw]
    else:
        values = list(MOCK_KEYWORDS.get(label, []))
    return _unique_nonempty(values)


def _keyword_regex(keyword: str) -> re.Pattern[str]:
    parts = [part for part in re.split(r"\s+", keyword.strip()) if part]
    body = r"\s+".join(re.escape(part) for part in parts)
    if len(parts) == 1:
        body = re.escape(parts[0])
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def _merge_token_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    cleaned = sorted((max(0, start), max(0, end)) for start, end in intervals if end > start)
    merged: list[tuple[int, int]] = []
    for start, end in cleaned:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _token_intervals_for_char_span(
    token_spans: list[tuple[int, int]],
    char_span: tuple[int, int] | None,
) -> list[tuple[int, int]]:
    if char_span is None:
        return []
    start, end = char_span
    intervals = [
        (index, index + 1)
        for index, (token_start, token_end) in enumerate(token_spans)
        if token_end > start and token_start < end
    ]
    return _merge_token_intervals(intervals)


def _subtract_token_intervals(
    intervals: list[tuple[int, int]],
    blocked: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    if not intervals:
        return []
    blocked = _merge_token_intervals(blocked)
    result: list[tuple[int, int]] = []
    for start, end in _merge_token_intervals(intervals):
        cursor = start
        for block_start, block_end in blocked:
            if block_end <= cursor:
                continue
            if block_start >= end:
                break
            if block_start > cursor:
                result.append((cursor, min(block_start, end)))
            cursor = max(cursor, block_end)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


def _keyword_token_windows(
    text: str,
    token_spans: list[tuple[int, int]],
    keywords: list[str],
    context_tokens: int,
) -> dict[str, list[tuple[int, int]]]:
    windows: dict[str, list[tuple[int, int]]] = {keyword: [] for keyword in keywords}
    if not token_spans:
        return windows
    radius = max(0, int(context_tokens))
    for keyword in keywords:
        pattern = _keyword_regex(keyword)
        for match in pattern.finditer(text):
            indices = [
                index
                for index, (token_start, token_end) in enumerate(token_spans)
                if token_end > match.start() and token_start < match.end()
            ]
            if not indices:
                continue
            start = max(0, indices[0] - radius)
            end = min(len(token_spans), indices[-1] + radius + 1)
            windows[keyword].append((start, end))
    return {
        keyword: _merge_token_intervals(intervals)
        for keyword, intervals in windows.items()
        if intervals
    }


def _complement_token_intervals(
    token_count: int,
    blocked: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    blocked = _merge_token_intervals(blocked)
    result: list[tuple[int, int]] = []
    cursor = 0
    for start, end in blocked:
        start = max(0, min(start, token_count))
        end = max(start, min(end, token_count))
        if start > cursor:
            result.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < token_count:
        result.append((cursor, token_count))
    return result


def _interval_char_span(
    token_spans: list[tuple[int, int]],
    interval: tuple[int, int],
) -> tuple[int, int, int]:
    start, end = interval
    return token_spans[start][0], token_spans[end - 1][1], end - start


def _weighted_mean_update(
    current_mean: list[float] | None,
    current_count: int,
    vector: list[float],
    weight: int,
) -> tuple[list[float], int]:
    weight = max(1, int(weight))
    if current_mean is None or current_count <= 0:
        return list(vector), weight
    total = current_count + weight
    ratio = weight / float(total)
    return [left + (right - left) * ratio for left, right in zip(current_mean, vector)], total


def _latent_for_token_interval(
    response: str,
    prompt_text: str,
    token_spans: list[tuple[int, int]],
    interval: tuple[int, int],
    model_backend,
    sae,
    layer_index: int,
) -> tuple[list[float], int]:
    start, end, _token_count = _interval_char_span(token_spans, interval)
    hidden_rows = model_backend.token_hidden_states_for_text_span(
        response,
        layer_index=layer_index,
        anchor_strategy="span_mean",
        token_span_policy="span_mean",
        char_span=(start, end),
        prompt_text=prompt_text,
    )
    latent_mean: list[float] | None = None
    latent_count = 0
    for hidden in hidden_rows:
        latent = sae.encode(hidden)
        latent_mean, latent_count = _weighted_mean_update(latent_mean, latent_count, latent, 1)
    if latent_mean is None:
        hidden = _hidden_for_span(response, prompt_text, start, end, model_backend, layer_index)
        latent_mean = sae.encode(hidden)
        latent_count = 1
    return latent_mean, latent_count


def _positive_part(value: float) -> float:
    return value if value > 0.0 else 0.0


def _normalized_entropy(values: list[float]) -> float:
    positives = [_positive_part(value) for value in values]
    total = sum(positives)
    if total <= 0.0 or len(positives) <= 1:
        return 1.0
    entropy = 0.0
    for value in positives:
        if value <= 0.0:
            continue
        probability = value / total
        entropy -= probability * math.log(probability)
    return entropy / math.log(len(positives))


def _label_reason_scores(
    keyword_mean: list[float],
    non_keyword_mean: list[float],
    keyword_stats: dict[str, dict[str, Any]],
    entropy_alpha: float,
) -> tuple[list[float], list[float]]:
    positive_mass = sum(_positive_part(value) for value in keyword_mean) or 1.0
    negative_mass = sum(_positive_part(value) for value in non_keyword_mean) or 1.0
    active_keywords = [
        stats["mean"]
        for stats in keyword_stats.values()
        if stats.get("mean") is not None and int(stats.get("count", 0)) > 0
    ]
    entropy_weights: list[float] = []
    scores: list[float] = []
    for index, positive_value in enumerate(keyword_mean):
        per_keyword_values = [float(row[index]) for row in active_keywords]
        entropy_weight = _normalized_entropy(per_keyword_values)
        entropy_weights.append(entropy_weight)
        score = (
            (_positive_part(float(positive_value)) / positive_mass)
            * (entropy_weight ** max(0.0, float(entropy_alpha)))
            - (_positive_part(float(non_keyword_mean[index])) / negative_mass)
        )
        scores.append(score)
    return scores, entropy_weights


def _sample_delta_feature_stats(
    sample_vectors: list[list[float]],
    latent_dim: int,
) -> tuple[list[float], list[float], list[float]]:
    sample_count = len(sample_vectors)
    if sample_count <= 0:
        zeros = [0.0 for _ in range(latent_dim)]
        return zeros, zeros, zeros
    try:
        import numpy as np
    except ImportError:
        sums = [0.0 for _ in range(latent_dim)]
        sum_squares = [0.0 for _ in range(latent_dim)]
        positive_counts = [0 for _ in range(latent_dim)]
        for row in sample_vectors:
            for index, value in enumerate(row):
                value = float(value)
                sums[index] += value
                sum_squares[index] += value * value
                if value > 0.0:
                    positive_counts[index] += 1
        means = [total / float(sample_count) for total in sums]
        coverage = [count / float(sample_count) for count in positive_counts]
        stability = []
        for index, mean_delta in enumerate(means):
            variance = max(0.0, (sum_squares[index] / float(sample_count)) - mean_delta * mean_delta)
            stability.append(mean_delta / (math.sqrt(variance) + 1e-8))
        return means, coverage, stability

    rows = np.asarray(sample_vectors, dtype="float32")
    if rows.ndim != 2 or rows.shape[1] != latent_dim:
        rows = np.asarray([list(row[:latent_dim]) for row in sample_vectors], dtype="float32")
    means_np = rows.mean(axis=0)
    std_np = rows.std(axis=0)
    coverage_np = (rows > 0.0).mean(axis=0)
    stability_np = means_np / (std_np + 1e-8)
    return means_np.tolist(), coverage_np.tolist(), stability_np.tolist()


def _light_feature_score(
    *,
    reason_score: float,
    coverage: float,
    stability: float,
    purity: float,
    keyword_entropy: float,
    stability_max: float,
) -> float:
    if reason_score <= 0.0 or coverage <= 0.0 or stability <= 0.0 or purity <= 0.0:
        return 0.0
    stability_factor = min(max(stability, 0.0), max(0.0, stability_max))
    return (
        reason_score
        * math.sqrt(coverage)
        * stability_factor
        * math.log1p(purity)
        * max(0.0, keyword_entropy)
    )


def _rank_reason_candidates(
    reason_scores: list[float],
    keyword_mean: list[float],
    non_keyword_mean: list[float],
    latent_diff: list[float],
    entropy_weights: list[float],
    sample_vectors: list[list[float]],
    limit: int,
    min_coverage: float,
    min_purity: float,
    stability_max: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mean_delta, coverage, stability = _sample_delta_feature_stats(sample_vectors, len(latent_diff))
    sae_limit = max(0, min(int(limit), len(latent_diff)))
    top_sae_indices = [
        index
        for index, _delta in sorted(
            enumerate(latent_diff),
            key=lambda item: (float(item[1]), -int(item[0])),
            reverse=True,
        )[:sae_limit]
    ]
    sae_rank_by_index = {index: rank for rank, index in enumerate(top_sae_indices, start=1)}
    for index in top_sae_indices:
        score = reason_scores[index]
        delta = float(latent_diff[index])
        positive = _positive_part(float(keyword_mean[index]))
        negative = _positive_part(float(non_keyword_mean[index]))
        purity = positive / (negative + 1e-8)
        feature_coverage = float(coverage[index])
        feature_stability = float(stability[index])
        light_score = _light_feature_score(
            reason_score=float(score),
            coverage=feature_coverage,
            stability=feature_stability,
            purity=purity,
            keyword_entropy=float(entropy_weights[index]),
            stability_max=stability_max,
        )
        if score <= 0.0 or delta <= 0.0:
            continue
        if feature_coverage < min_coverage or purity < min_purity or light_score <= 0.0:
            continue
        rows.append(
            {
                "feature_index": int(index),
                "reason_score": float(score),
                "light_score": float(light_score),
                "keyword_mean_activation": float(keyword_mean[index]),
                "non_keyword_mean_activation": float(non_keyword_mean[index]),
                "activation_delta": delta,
                "sample_mean_delta": float(mean_delta[index]),
                "coverage": feature_coverage,
                "stability": feature_stability,
                "purity": float(purity),
                "keyword_entropy": float(entropy_weights[index]),
                "filter_passed": True,
                "sae_impact_rank": int(sae_rank_by_index[index]),
            }
        )
    rows.sort(
        key=lambda item: (
            float(item["light_score"]),
            float(item["reason_score"]),
            float(item["activation_delta"]),
            -int(item["feature_index"]),
        ),
        reverse=True,
    )
    for rank, item in enumerate(rows, start=1):
        item["candidate_rank"] = rank
    return rows


def _single_feature_decoded_vector(sae, latent_dim: int, feature_index: int, value: float) -> list[float]:
    latent = [0.0 for _ in range(int(latent_dim))]
    latent[int(feature_index)] = float(value)
    decoded = sae.decode(latent)
    decoded_norm = l2_norm(decoded)
    if decoded_norm > 0.0:
        decoded = scale(decoded, 1.0 / decoded_norm)
    return decoded


def _reasoning_signal_score(features: dict[str, Any]) -> float:
    return (
        0.30 * float(features.get("step_count", 0.0) or 0.0)
        + 0.70 * float(features.get("verification_hits", 0.0) or 0.0)
        + 0.90 * float(features.get("self_correction_hits", 0.0) or 0.0)
        + 0.20 * float(features.get("keyword_signal_hits", 0.0) or 0.0)
        + 0.10 * float(features.get("reasoning_trace_score", 0.0) or 0.0)
    )


def _keyword_hit_count(text: str, keywords: list[str]) -> int:
    return sum(len(list(_keyword_regex(keyword).finditer(text))) for keyword in keywords)


def _validate_single_feature_candidates(
    config: ExperimentConfig,
    sae,
    model_backend,
    questions: list[QuestionRecord],
    label_candidates: dict[str, list[dict[str, Any]]],
    latent_dim: int,
) -> dict[str, list[dict[str, Any]]]:
    max_questions = int(getattr(config.vector, "single_feature_validation_max_questions", 0) or 0)
    if max_questions <= 0 or not questions:
        return {
            label: [{**candidate, "validation_skipped": True, "validation_effective": True} for candidate in candidates]
            for label, candidates in label_candidates.items()
        }
    validation_questions = questions[:max_questions]
    alpha_config = getattr(config.vector, "single_feature_validation_alpha", None)
    if alpha_config is None:
        alpha = float(getattr(config.evaluation, "primary_alpha", 1.0) or 1.0)
    else:
        alpha = float(alpha_config)
    generation_options = _evaluation_generation_options(config)
    baseline: dict[str, dict[str, Any]] = {}
    for question in validation_questions:
        response = model_backend.generate_response(
            question,
            "direct",
            injection=None,
            generation_options=generation_options,
        )
        clean_response = strip_tag_markup(normalize_generated_text(response))
        baseline[question.id] = {
            "correct": answers_match(
                _predict_final_answer(question, response, config),
                question.gold_answer,
                metadata=question.metadata,
            ),
            "features": response_features(clean_response),
            "clean_response": clean_response,
        }

    min_score_delta = float(getattr(config.vector, "single_feature_validation_min_score_delta", 0.0) or 0.0)
    validated: dict[str, list[dict[str, Any]]] = {}
    for label, candidates in label_candidates.items():
        keywords = _label_keywords(config, label)
        validated[label] = []
        for candidate in candidates:
            feature_index = int(candidate["feature_index"])
            feature_value = float(candidate.get("activation_delta", 1.0) or 1.0)
            vector = _single_feature_decoded_vector(sae, latent_dim, feature_index, feature_value)
            injected_correct = 0
            baseline_correct = 0
            score_deltas: list[float] = []
            keyword_deltas: list[float] = []
            for question in validation_questions:
                base = baseline[question.id]
                baseline_correct += 1 if bool(base["correct"]) else 0
                injection = InjectionSpec(
                    vector=vector,
                    alpha=alpha,
                    name=f"{label}:{feature_index}",
                    token_policy=config.model_backend.injection_token_policy,
                    hook_module=config.model_backend.hook_module,
                )
                response = model_backend.generate_response(
                    question,
                    "direct",
                    injection=injection,
                    generation_options=generation_options,
                )
                clean_response = strip_tag_markup(normalize_generated_text(response))
                final_answer = _predict_final_answer(question, response, config)
                if answers_match(final_answer, question.gold_answer, metadata=question.metadata):
                    injected_correct += 1
                features = response_features(clean_response)
                score_deltas.append(_reasoning_signal_score(features) - _reasoning_signal_score(base["features"]))
                keyword_deltas.append(
                    float(_keyword_hit_count(clean_response, keywords))
                    - float(_keyword_hit_count(str(base["clean_response"]), keywords))
                )
            question_count = max(1, len(validation_questions))
            accuracy_delta = (injected_correct - baseline_correct) / float(question_count)
            reasoning_score_delta = mean(score_deltas)
            label_keyword_delta = mean(keyword_deltas)
            effective = accuracy_delta > 0.0 or (
                accuracy_delta >= 0.0
                and (
                    reasoning_score_delta > min_score_delta
                    or label_keyword_delta > 0.0
                )
            )
            validated[label].append(
                {
                    **candidate,
                    "validation_alpha": alpha,
                    "validation_question_count": len(validation_questions),
                    "baseline_accuracy": baseline_correct / float(question_count),
                    "single_feature_accuracy": injected_correct / float(question_count),
                    "accuracy_delta": accuracy_delta,
                    "reasoning_score_delta": reasoning_score_delta,
                    "label_keyword_delta": label_keyword_delta,
                    "validation_effective": effective,
                }
            )
    return validated


def _select_validated_features(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        candidate
        for candidate in candidates
        if bool(candidate.get("validation_effective", False))
    ]
    selected.sort(
        key=lambda item: (
            float(item.get("accuracy_delta", 0.0) or 0.0),
            float(item.get("reasoning_score_delta", 0.0) or 0.0),
            float(item.get("light_score", 0.0) or 0.0),
            float(item.get("reason_score", 0.0) or 0.0),
            float(item.get("activation_delta", 0.0) or 0.0),
            -int(item.get("feature_index", 0) or 0),
        ),
        reverse=True,
    )
    for rank, item in enumerate(selected, start=1):
        item["selected_rank"] = rank
    return selected


def estimate_vector(config: ExperimentConfig) -> TaggedVectorArtifact:
    trajectory_path = _trajectory_path(config)
    if not _jsonl_exists_with_rows(trajectory_path):
        generate_tagged_trajectories(config)
    trajectories = _load_tagged_trajectories(trajectory_path)
    if not trajectories:
        raise ValueError("No tagged trajectories found. Run generate_tagged_trajectories first.")
    tuning_questions = _load_questions(config.paths.tuning_question_path)
    question_by_id = {question.id: question for question in tuning_questions}

    def _question_text_for(trajectory: TaggedTrajectoryRecord) -> str:
        base_id = trajectory.id.split("::", 1)[0]
        question = question_by_id.get(base_id)
        return question.question if question is not None else ""

    layer_index = _resolved_layer_index(config)
    sae = load_sae(config.sae, layer_index)
    model_backend = build_model_backend(config.model_backend)
    latent_top_k = max(1, int(config.vector.latent_top_k))
    candidate_top_k = max(1, int(getattr(config.vector, "candidate_top_k", 50) or 50))
    context_tokens = max(0, int(getattr(config.vector, "keyword_context_window_tokens", 2) or 0))
    entropy_alpha = float(getattr(config.vector, "reason_score_entropy_alpha", 1.0) or 0.0)
    min_coverage = max(0.0, float(getattr(config.vector, "feature_min_coverage", 0.05) or 0.0))
    min_purity = max(0.0, float(getattr(config.vector, "feature_min_purity", 1.0) or 0.0))
    stability_max = max(0.0, float(getattr(config.vector, "feature_stability_max", 3.0) or 0.0))
    label_stats: dict[str, dict[str, Any]] = {}
    for label in _resolved_tag_labels(config):
        keywords = _label_keywords(config, label)
        label_stats[label] = {
            "keywords": keywords,
            "positive_mean": None,
            "positive_count": 0,
            "negative_mean": None,
            "negative_count": 0,
            "sample_vectors": [],
            "keyword_stats": {
                keyword: {"mean": None, "count": 0}
                for keyword in keywords
            },
        }
    _write_status(
        config,
        "estimate_vector",
        "running",
        trajectory_count=len(trajectories),
        layer_index=layer_index,
        latent_top_k=latent_top_k,
        candidate_top_k=candidate_top_k,
        keyword_context_window_tokens=context_tokens,
        feature_min_coverage=min_coverage,
        feature_min_purity=min_purity,
    )
    for trajectory in trajectories:
        if config.vector.require_boxed_final_answer and not trajectory.format_valid:
            continue
        question_text = _question_text_for(trajectory)
        token_spans = _token_spans(trajectory.response)
        if not token_spans:
            continue
        ignore_intervals = _token_intervals_for_char_span(
            token_spans,
            final_boxed_answer_span(trajectory.response),
        )
        latent_cache: dict[tuple[int, int], tuple[list[float], int]] = {}

        def _cached_latent(interval: tuple[int, int]) -> tuple[list[float], int]:
            if interval not in latent_cache:
                latent_cache[interval] = _latent_for_token_interval(
                    trajectory.response,
                    question_text,
                    token_spans,
                    interval,
                    model_backend,
                    sae,
                    layer_index,
                )
            return latent_cache[interval]

        for label, stats in label_stats.items():
            keywords = list(stats["keywords"])
            if not keywords:
                continue
            windows_by_keyword = _keyword_token_windows(
                trajectory.response,
                token_spans,
                keywords,
                context_tokens,
            )
            positive_intervals = _merge_token_intervals(
                [
                    interval
                    for intervals in windows_by_keyword.values()
                    for interval in intervals
                ]
            )
            positive_intervals = _subtract_token_intervals(positive_intervals, ignore_intervals)
            if not positive_intervals:
                continue
            negative_intervals = _complement_token_intervals(
                len(token_spans),
                positive_intervals + ignore_intervals,
            )
            if not negative_intervals:
                continue

            local_positive_mean: list[float] | None = None
            local_positive_count = 0
            for interval in positive_intervals:
                latent, token_count = _cached_latent(interval)
                local_positive_mean, local_positive_count = _weighted_mean_update(
                    local_positive_mean,
                    local_positive_count,
                    latent,
                    token_count,
                )
                stats["positive_mean"], stats["positive_count"] = _weighted_mean_update(
                    stats["positive_mean"],
                    int(stats["positive_count"]),
                    latent,
                    token_count,
                )

            for keyword, intervals in windows_by_keyword.items():
                keyword_stats = stats["keyword_stats"].setdefault(keyword, {"mean": None, "count": 0})
                for interval in _subtract_token_intervals(intervals, ignore_intervals):
                    latent, token_count = _cached_latent(interval)
                    keyword_stats["mean"], keyword_stats["count"] = _weighted_mean_update(
                        keyword_stats["mean"],
                        int(keyword_stats["count"]),
                        latent,
                        token_count,
                    )

            local_negative_mean: list[float] | None = None
            local_negative_count = 0
            for interval in negative_intervals:
                latent, token_count = _cached_latent(interval)
                local_negative_mean, local_negative_count = _weighted_mean_update(
                    local_negative_mean,
                    local_negative_count,
                    latent,
                    token_count,
                )
                stats["negative_mean"], stats["negative_count"] = _weighted_mean_update(
                    stats["negative_mean"],
                    int(stats["negative_count"]),
                    latent,
                    token_count,
                )
            if local_positive_mean is not None and local_negative_mean is not None:
                stats["sample_vectors"].append(sub(local_positive_mean, local_negative_mean))

    label_candidates: dict[str, list[dict[str, Any]]] = {}
    label_intermediates: dict[str, dict[str, Any]] = {}
    for label, stats in label_stats.items():
        keyword_mean = stats["positive_mean"]
        non_keyword_mean = stats["negative_mean"]
        if (
            keyword_mean is None
            or non_keyword_mean is None
            or not stats["sample_vectors"]
            or int(stats["positive_count"]) <= 0
            or int(stats["negative_count"]) <= 0
        ):
            continue
        latent_diff = sub(keyword_mean, non_keyword_mean)
        reason_scores, entropy_weights = _label_reason_scores(
            keyword_mean,
            non_keyword_mean,
            stats["keyword_stats"],
            entropy_alpha,
        )
        candidates = _rank_reason_candidates(
            reason_scores,
            keyword_mean,
            non_keyword_mean,
            latent_diff,
            entropy_weights,
            stats["sample_vectors"],
            candidate_top_k,
            min_coverage,
            min_purity,
            stability_max,
        )
        if not candidates:
            continue
        label_candidates[label] = candidates
        label_intermediates[label] = {
            "stats": stats,
            "keyword_mean": keyword_mean,
            "non_keyword_mean": non_keyword_mean,
            "latent_diff": latent_diff,
            "reason_scores": reason_scores,
            "candidates": candidates,
        }

    validated_candidates = _validate_single_feature_candidates(
        config,
        sae,
        model_backend,
        tuning_questions,
        label_candidates,
        int(sae.latent_dim),
    )

    label_vectors: dict[str, dict[str, Any]] = {}
    for label, payload in label_intermediates.items():
        stats = payload["stats"]
        candidates = validated_candidates.get(label, payload["candidates"])
        selected = _select_validated_features(candidates)
        if not selected:
            continue
        top_indices = [int(item["feature_index"]) for item in selected]
        top_values = [float(item["activation_delta"]) for item in selected]
        sparse_latent = sparse_vector(int(sae.latent_dim), top_indices, top_values)
        decoded = sae.decode(sparse_latent)
        # L2 归一化,使不同 label 的 steering 强度可比,alpha 不再被向量量纲主导。
        decoded_norm = l2_norm(decoded)
        if decoded_norm > 0.0:
            decoded = scale(decoded, 1.0 / decoded_norm)
        label_vectors[label] = LabelVectorRecord(
            label_name=label,
            relevant_count=int(stats["positive_count"]),
            irrelevant_count=int(stats["negative_count"]),
            sample_count=len(stats["sample_vectors"]),
            latent_dim=len(payload["latent_diff"]),
            top_k=latent_top_k,
            latent_diff=payload["latent_diff"],
            latent_diff_top_indices=top_indices,
            latent_diff_top_values=top_values,
            sparse_latent=sparse_latent,
            decoded_vector=decoded,
            label_keywords=list(stats["keywords"]),
            keyword_mean_activation=payload["keyword_mean"],
            non_keyword_mean_activation=payload["non_keyword_mean"],
            reason_scores=payload["reason_scores"],
            candidate_top_k=candidate_top_k,
            feature_selection_method="reason_score_coverage_stability_purity",
            feature_min_coverage=min_coverage,
            feature_min_purity=min_purity,
            candidate_features=candidates,
            selected_features=selected,
            selected_feature_count=len(selected),
        ).to_dict()
    if not label_vectors:
        raise ValueError("No valid label vectors were estimated from the tagged trajectories.")
    available_labels = list(label_vectors)
    primary_label = config.vector.primary_label if config.vector.primary_label in label_vectors else available_labels[0]
    artifact = TaggedVectorArtifact(
        experiment_name=config.experiment_name,
        layer_index=layer_index,
        token_span_policy="span_mean",
        extraction_space="sae_latent",
        hidden_dim=sae.input_dim,
        latent_dim=sae.latent_dim,
        latent_top_k=latent_top_k,
        label_vectors=label_vectors,
        primary_label=primary_label,
        selected_label=primary_label,
        selected_alpha=None,
    )
    write_json(config.paths.vector_path, artifact.to_dict())
    _write_status(config, "estimate_vector", "completed", label_count=len(label_vectors), primary_label=primary_label, vector_path=config.paths.vector_path)
    return artifact


def _prediction_record(
    question: QuestionRecord,
    condition: str,
    response: str,
    final_answer: str,
    alpha: float,
    vector_name: str | None,
    *,
    eval_suite_name: str | None = None,
) -> PredictionRecord:
    clean_response = strip_tag_markup(normalize_generated_text(response))
    return PredictionRecord(
        sample_id=question.id,
        condition=condition,
        task_bucket=question.task_bucket,
        response=response,
        final_answer=final_answer,
        correct=answers_match(final_answer, question.gold_answer, metadata=question.metadata),
        alpha=alpha,
        vector_name=vector_name,
        routing_events=[],
        question_text=question.question,
        features=response_features(clean_response),
        eval_suite_name=eval_suite_name,
    )


def _aggregate(predictions: list[PredictionRecord]) -> dict[str, Any]:
    if not predictions:
        return {
            "count": 0,
            "accuracy": 0.0,
            "avg_output_length_words": 0.0,
            "avg_step_count": 0.0,
            "avg_verification_hits": 0.0,
            "avg_self_correction_hits": 0.0,
            "avg_keyword_signal_hits": 0.0,
            "avg_reasoning_trace_score": 0.0,
            "avg_format_style_score": 0.0,
            "reflection_keyword_rate": 0.0,
            "keyword_signal_rate": 0.0,
            "verification_rate": 0.0,
            "self_correction_rate": 0.0,
        }
    count = len(predictions)
    correct = sum(1 for prediction in predictions if prediction.correct)
    avg = lambda key: mean([float(prediction.features.get(key, 0.0)) for prediction in predictions])
    rate = lambda key: mean([1.0 if prediction.features.get(key, 0) else 0.0 for prediction in predictions])
    return {
        "count": count,
        "accuracy": correct / float(count),
        "avg_output_length_words": avg("output_length_words"),
        "avg_step_count": avg("step_count"),
        "avg_verification_hits": avg("verification_hits"),
        "avg_self_correction_hits": avg("self_correction_hits"),
        "avg_keyword_signal_hits": avg("keyword_signal_hits"),
        "avg_reasoning_trace_score": avg("reasoning_trace_score"),
        "avg_format_style_score": avg("format_style_score"),
        "reflection_keyword_rate": rate("reflection_keyword_hits"),
        "keyword_signal_rate": rate("has_keyword_signal"),
        "verification_rate": rate("verification_hits"),
        "self_correction_rate": rate("self_correction_hits"),
    }


def _normalize_conditions(conditions: list[str] | None) -> list[str]:
    normalized: list[str] = []
    for condition in conditions or ["base", "injected_static", "injected_dynamic"]:
        value = str(condition).strip().lower()
        if not value:
            continue
        if value == "injected":
            value = "injected_static"
        if value not in normalized:
            normalized.append(value)
    return normalized or ["base", "injected_static", "injected_dynamic"]


def _best_condition(overall: dict[str, dict[str, Any]]) -> tuple[str | None, float]:
    priority = {"injected_dynamic": 2, "injected_static": 1, "base": 0}
    best_name: str | None = None
    best_score: tuple[float, int, int] | None = None
    for condition, metrics in overall.items():
        accuracy = float(metrics.get("accuracy", 0.0) or 0.0)
        count = int(metrics.get("count", 0) or 0)
        score = (accuracy, priority.get(condition, -1), count)
        if best_score is None or score > best_score:
            best_name = condition
            best_score = score
    return best_name, 0.0 if best_score is None else float(best_score[0])


def _by_task_bucket(predictions_by_condition: dict[str, list[PredictionRecord]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for condition, predictions in predictions_by_condition.items():
        grouped: dict[str, list[PredictionRecord]] = {}
        for prediction in predictions:
            grouped.setdefault(prediction.task_bucket, []).append(prediction)
        result[condition] = {
            task_bucket: _aggregate(rows)
            for task_bucket, rows in sorted(grouped.items())
        }
    return result


def _limit_questions(questions: list[QuestionRecord], max_questions: int) -> list[QuestionRecord]:
    if max_questions <= 0 or max_questions >= len(questions):
        return questions
    return questions[:max_questions]


def _evaluation_suites(config: ExperimentConfig) -> list[dict[str, Any]]:
    raw_suites = list(getattr(config.evaluation, 'eval_suites', []) or [])
    if not raw_suites:
        return [
            {
                'name': Path(config.paths.eval_question_path).stem,
                'question_path': config.paths.eval_question_path,
                'max_questions': int(config.evaluation.max_eval_questions or 0),
            }
        ]
    suites: list[dict[str, Any]] = []
    for index, raw_suite in enumerate(raw_suites, start=1):
        if not isinstance(raw_suite, dict):
            raise ValueError(f'evaluation.eval_suites[{index - 1}] must be an object')
        question_path = str(raw_suite.get('question_path', '')).strip()
        if not question_path:
            raise ValueError(f'evaluation.eval_suites[{index - 1}] is missing question_path')
        name = str(raw_suite.get('name', '')).strip() or Path(question_path).stem or f'eval_{index}'
        suites.append(
            {
                'name': name,
                'question_path': question_path,
                'max_questions': int(raw_suite.get('max_questions', config.evaluation.max_eval_questions or 0) or 0),
            }
        )
    return suites


def _evaluation_generation_options(config: ExperimentConfig) -> dict[str, Any]:
    # Eval uses deterministic decoding so base/static comparisons are reproducible.
    return {
        'temperature': 0.0,
        'top_p': 1.0,
        'do_sample': False,
        'max_new_tokens': int(config.model_backend.max_new_tokens),
    }


def _evaluation_summary(
    predictions: list[PredictionRecord],
    *,
    alpha_grid: list[float],
    label_names: list[str],
    best_label: str,
    best_alpha: float,
    include_dynamic: bool,
) -> dict[str, Any]:
    base_predictions = [prediction for prediction in predictions if prediction.condition == 'base']
    static_predictions = [prediction for prediction in predictions if prediction.condition == 'injected_static']
    dynamic_predictions = [prediction for prediction in predictions if prediction.condition == 'injected_dynamic']
    selected_predictions = [
        prediction
        for prediction in static_predictions
        if prediction.vector_name == best_label and abs(prediction.alpha - best_alpha) < 1e-9
    ]
    static_by_alpha = {
        alpha: [
            prediction
            for prediction in static_predictions
            if prediction.vector_name == best_label and abs(prediction.alpha - alpha) < 1e-9
        ]
        for alpha in alpha_grid
    }
    overall = {'base': _aggregate(base_predictions), 'injected_static': _aggregate(selected_predictions)}
    if include_dynamic:
        overall['injected_dynamic'] = _aggregate(dynamic_predictions)
    best_condition, best_condition_accuracy = _best_condition(overall)
    by_task_bucket = _by_task_bucket(
        {
            'base': base_predictions,
            'injected_static': selected_predictions,
            **({'injected_dynamic': dynamic_predictions} if include_dynamic else {}),
        }
    )
    alpha_scores = {
        str(alpha): _aggregate(static_by_alpha[alpha]).get('accuracy', 0.0)
        for alpha in alpha_grid
    }
    return {
        'question_count': len(base_predictions),
        'best_condition': best_condition,
        'best_condition_accuracy': best_condition_accuracy,
        'overall': overall,
        'by_task_bucket': by_task_bucket,
        'by_label': {
            label: {
                'injected_static': _aggregate(
                    [
                        prediction
                        for prediction in static_predictions
                        if prediction.vector_name == label and abs(prediction.alpha - best_alpha) < 1e-9
                    ]
                )
            }
            for label in label_names
        },
        'by_alpha': {
            str(alpha): {
                'overall': {'base': _aggregate(base_predictions), 'injected_static': _aggregate(static_by_alpha[alpha])},
                'by_label': {
                    label: _aggregate(
                        [
                            prediction
                            for prediction in static_predictions
                            if prediction.vector_name == label and abs(prediction.alpha - alpha) < 1e-9
                        ]
                    )
                    for label in label_names
                },
            }
            for alpha in alpha_grid
        },
        'alpha_scores': alpha_scores,
    }


def _router_questions(config: ExperimentConfig) -> list[QuestionRecord]:
    split = str(config.router_training.dataset_split or "tuning").strip().lower()
    path = config.paths.eval_question_path if split == "eval" else config.paths.tuning_question_path
    questions = _load_questions(path)
    limit = int(config.router_training.max_questions or 0)
    return questions[:limit] if limit > 0 else questions


def _candidate_payloads_from_artifact(artifact: TaggedVectorArtifact, label_names: list[str] | None = None) -> list[dict[str, Any]]:
    names = [label for label in (label_names or list(artifact.label_vectors)) if label in artifact.label_vectors]
    return [{"name": label, "behavior_label": label, "vector": list(artifact.label_vectors[label]["decoded_vector"])} for label in names]


def _composite_vector_from_artifact(artifact: TaggedVectorArtifact) -> list[float]:
    total = sum(
        int(artifact.label_vectors[label].get('relevant_count', 0))
        for label in artifact.label_vectors
    )
    n = len(artifact.label_vectors)
    if total == 0 or n == 0:
        weights = {label: 1.0 / max(n, 1) for label in artifact.label_vectors}
    else:
        weights = {
            label: int(artifact.label_vectors[label].get('relevant_count', 0)) / total
            for label in artifact.label_vectors
        }
    dim = int(artifact.hidden_dim)
    composite = [0.0] * dim
    for label, w in weights.items():
        vec = artifact.label_vectors[label]['decoded_vector']
        for i, v in enumerate(vec):
            composite[i] += w * float(v)
    return composite


def _predict_final_answer(question: QuestionRecord, response: str, config: ExperimentConfig) -> str:
    return extract_final_answer_supervised(response, api_key=_resolve_api_key(config), gold_answer=question.gold_answer, metadata=question.metadata)


def _static_predictions_for_question(
    question: QuestionRecord,
    config: ExperimentConfig,
    artifact: TaggedVectorArtifact,
    model_backend,
    alpha_grid: list[float],
    label_names: list[str],
    *,
    generation_options: dict[str, Any] | None = None,
    eval_suite_name: str | None = None,
) -> tuple[PredictionRecord, list[PredictionRecord]]:
    base_response = model_backend.generate_response(
        question,
        'direct',
        injection=None,
        generation_options=generation_options,
    )
    base_prediction = _prediction_record(
        question,
        'base',
        base_response,
        _predict_final_answer(question, base_response, config),
        0.0,
        None,
        eval_suite_name=eval_suite_name,
    )
    static_predictions: list[PredictionRecord] = []
    for alpha in alpha_grid:
        for label in label_names:
            injection = InjectionSpec(
                vector=list(artifact.label_vectors[label]['decoded_vector']),
                alpha=float(alpha),
                name=label,
                token_policy=config.model_backend.injection_token_policy,
                hook_module=config.model_backend.hook_module,
            )
            response = model_backend.generate_response(
                question,
                'direct',
                injection=injection,
                generation_options=generation_options,
            )
            static_predictions.append(
                _prediction_record(
                    question,
                    'injected_static',
                    response,
                    _predict_final_answer(question, response, config),
                    float(alpha),
                    label,
                    eval_suite_name=eval_suite_name,
                )
            )
    return base_prediction, static_predictions


def _sanitize_routing_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for event in events:
        event_copy = dict(event)
        event_copy["candidate_scores"] = [{k: v for k, v in dict(item).items() if k != "vector"} for item in list(event_copy.get("candidate_scores", []))]
        event_copy["selected"] = [{k: v for k, v in dict(item).items() if k != "vector"} for item in list(event_copy.get("selected", []))]
        sanitized.append(event_copy)
    return sanitized


def _fallback_static_selection(
    config: ExperimentConfig,
    artifact: TaggedVectorArtifact,
    alpha_grid: list[float],
    label_names: list[str],
    *,
    allow_saved_selection: bool = True,
) -> tuple[str, float, str]:
    label = (
        artifact.selected_label
        if allow_saved_selection and artifact.selected_label in label_names
        else artifact.primary_label if artifact.primary_label in label_names
        else label_names[0]
    )
    alpha_candidates = set(alpha_grid)
    if allow_saved_selection and artifact.selected_alpha is not None and float(artifact.selected_alpha) in alpha_candidates:
        alpha = float(artifact.selected_alpha)
    elif float(config.evaluation.primary_alpha) in alpha_candidates:
        alpha = float(config.evaluation.primary_alpha)
    else:
        alpha = float(alpha_grid[0])
    return label, alpha, "configured"


def _select_static_variant(
    config: ExperimentConfig,
    artifact: TaggedVectorArtifact,
    model_backend,
    alpha_grid: list[float],
    label_names: list[str],
    *,
    generation_options: dict[str, Any] | None = None,
) -> tuple[str, float, str]:
    tuning_path = Path(config.paths.tuning_question_path).expanduser().resolve()
    eval_paths = {
        Path(str(suite['question_path'])).expanduser().resolve()
        for suite in _evaluation_suites(config)
    }
    if tuning_path in eval_paths:
        return _fallback_static_selection(
            config,
            artifact,
            alpha_grid,
            label_names,
            allow_saved_selection=False,
        )

    questions = _load_questions(str(tuning_path))
    if not questions:
        return _fallback_static_selection(config, artifact, alpha_grid, label_names)

    n_q = len(questions)
    print(f"[tuning] start: {n_q} questions x {len(alpha_grid)} alphas x {len(label_names)} labels", flush=True)
    best_label, best_alpha, _ = _fallback_static_selection(config, artifact, alpha_grid, label_names)
    predictions_by_pair: dict[tuple[str, float], list[PredictionRecord]] = {}
    for q_idx, question in enumerate(questions, start=1):
        print(f"[tuning] question {q_idx}/{n_q}  id={question.id}", flush=True)
        _base_prediction, static_predictions = _static_predictions_for_question(
            question,
            config,
            artifact,
            model_backend,
            alpha_grid,
            label_names,
            generation_options=generation_options,
        )
        for prediction in static_predictions:
            if prediction.vector_name is None:
                continue
            predictions_by_pair.setdefault(
                (str(prediction.vector_name), float(prediction.alpha)),
                [],
            ).append(prediction)
    if not predictions_by_pair:
        return _fallback_static_selection(config, artifact, alpha_grid, label_names)

    best_accuracy = float("-inf")
    for alpha in alpha_grid:
        for label in label_names:
            accuracy = float(
                _aggregate(
                    predictions_by_pair.get((label, float(alpha)), []),
                ).get("accuracy", 0.0)
            )
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_label = label
                best_alpha = float(alpha)
    for alpha in alpha_grid:
        for label in label_names:
            acc = float(_aggregate(predictions_by_pair.get((label, float(alpha)), [])).get("accuracy", 0.0))
            print(f"[tuning] alpha={alpha}  label={label}  accuracy={acc:.4f}", flush=True)
    print(f"[tuning] done  best_label={best_label}  best_alpha={best_alpha}  accuracy={best_accuracy:.4f}", flush=True)
    return best_label, best_alpha, "tuning"

def evaluate(config: ExperimentConfig) -> dict[str, Any]:
    artifact = TaggedVectorArtifact.from_dict(read_json(config.paths.vector_path))
    model_backend = build_model_backend(config.model_backend)
    alpha_grid = sorted({float(alpha) for alpha in (config.evaluation.alpha_grid or [config.evaluation.primary_alpha])})
    if getattr(config.evaluation, 'composite_vector_injection', False):
        composite_vec = _composite_vector_from_artifact(artifact)
        artifact.label_vectors['composite'] = {
            'label_name': 'composite',
            'relevant_count': sum(int(artifact.label_vectors[l].get('relevant_count', 0)) for l in list(artifact.label_vectors)),
            'irrelevant_count': 0,
            'sample_count': 0,
            'latent_dim': int(artifact.latent_dim),
            'top_k': int(artifact.latent_top_k),
            'latent_diff': [],
            'latent_diff_top_indices': [],
            'latent_diff_top_values': [],
            'sparse_latent': [],
            'decoded_vector': composite_vec,
        }
        label_names = ['composite']
    else:
        label_names = [label for label in (config.evaluation.variant_names or list(artifact.label_vectors)) if label in artifact.label_vectors]
        if not label_names:
            label_names = list(artifact.label_vectors)
    print(f"[evaluate] labels={label_names}  alpha_grid={alpha_grid}", flush=True)
    eval_generation_options = _evaluation_generation_options(config)
    print(f"[evaluate] running tuning variant selection...", flush=True)
    best_label, best_alpha, selection_source = _select_static_variant(
        config,
        artifact,
        model_backend,
        alpha_grid,
        label_names,
        generation_options=eval_generation_options,
    )
    requested_conditions = set(_normalize_conditions(config.evaluation.conditions))
    include_dynamic = 'injected_dynamic' in requested_conditions
    router_artifact = None
    if include_dynamic:
        router_path = Path(config.paths.router_artifact_path).expanduser()
        if not router_path.exists():
            train_router_policy(config)
        router_artifact = read_json(router_path)
    predictions: list[PredictionRecord] = []
    write_jsonl(config.paths.predictions_path, [])
    if config.paths.routing_trace_path:
        write_jsonl(config.paths.routing_trace_path, [])
    eval_suites = _evaluation_suites(config)
    suite_payloads: list[tuple[dict[str, Any], list[QuestionRecord]]] = []
    for suite in eval_suites:
        suite_questions = _limit_questions(
            _load_questions(str(suite['question_path'])),
            int(suite['max_questions'] or 0),
        )
        suite_payloads.append((suite, suite_questions))
    total_eval_questions = sum(len(suite_questions) for _suite, suite_questions in suite_payloads)
    _write_status(
        config,
        'evaluate',
        'running',
        question_count=total_eval_questions,
        eval_suite_count=len(suite_payloads),
        label_count=len(label_names),
        alpha_grid=alpha_grid,
    )
    print(f"[evaluate] best_label={best_label}  best_alpha={best_alpha}  source={selection_source}", flush=True)
    print(f"[evaluate] total eval questions={total_eval_questions}  suites={len(suite_payloads)}", flush=True)
    completed_questions = 0
    per_eval_suite: dict[str, dict[str, Any]] = {}
    for suite, eval_questions in suite_payloads:
        suite_name = str(suite['name'])
        print(f"[evaluate] suite '{suite_name}': {len(eval_questions)} questions", flush=True)
        suite_predictions: list[PredictionRecord] = []
        for suite_question_index, question in enumerate(eval_questions, start=1):
            print(f"[evaluate]   {suite_name} {suite_question_index}/{len(eval_questions)}  id={question.id}", flush=True)
            base_prediction, static_predictions = _static_predictions_for_question(
                question,
                config,
                artifact,
                model_backend,
                alpha_grid,
                label_names,
                generation_options=eval_generation_options,
                eval_suite_name=suite_name,
            )
            question_predictions: list[PredictionRecord] = [base_prediction, *static_predictions]
            if include_dynamic and router_artifact is not None:
                trace_events: list[dict[str, Any]] = []
                dynamic_response = model_backend.generate_response(
                    question,
                    'direct',
                    injection=InjectionSpec(
                        vector=[0.0 for _ in range(int(artifact.hidden_dim))],
                        alpha=max(float(value) for value in router_artifact.get('alpha_buckets', alpha_grid or [1.0])),
                        name='dispatcher',
                        token_policy='step_boundary',
                        hook_module=config.model_backend.hook_module,
                        candidates=_candidate_payloads_from_artifact(artifact, label_names),
                        routing_top_n=int(router_artifact.get('top_n', config.router_training.top_n)),
                        learned_router=router_artifact,
                        trace_events=trace_events,
                    ),
                    generation_options=eval_generation_options,
                )
                prediction = _prediction_record(
                    question,
                    'injected_dynamic',
                    dynamic_response,
                    _predict_final_answer(question, dynamic_response, config),
                    float(config.evaluation.primary_alpha),
                    'dispatcher',
                    eval_suite_name=suite_name,
                )
                prediction.routing_events = _sanitize_routing_events(trace_events)
                question_predictions.append(prediction)
                if config.paths.routing_trace_path and prediction.routing_events:
                    append_jsonl(
                        config.paths.routing_trace_path,
                        [
                            {
                                'eval_suite_name': suite_name,
                                'sample_id': question.id,
                                'condition': 'injected_dynamic',
                                'vector_name': 'dispatcher',
                                **event,
                            }
                            for event in prediction.routing_events
                        ],
                    )
            predictions.extend(question_predictions)
            suite_predictions.extend(question_predictions)
            append_jsonl(config.paths.predictions_path, [prediction.to_dict() for prediction in question_predictions])
            completed_questions += 1
            _write_status(
                config,
                'evaluate',
                'running',
                question_count=total_eval_questions,
                completed_questions=completed_questions,
                current_eval_suite=suite_name,
                current_suite_completed_questions=suite_question_index,
                current_suite_question_count=len(eval_questions),
                eval_suite_count=len(suite_payloads),
                label_count=len(label_names),
                alpha_grid=alpha_grid,
                predictions_path=config.paths.predictions_path,
                routing_trace_path=config.paths.routing_trace_path,
            )
        suite_summary = _evaluation_summary(
            suite_predictions,
            alpha_grid=alpha_grid,
            label_names=label_names,
            best_label=best_label,
            best_alpha=best_alpha,
            include_dynamic=include_dynamic,
        )
        suite_summary['question_path'] = str(suite['question_path'])
        suite_summary['max_questions'] = int(suite['max_questions'] or 0)
        per_eval_suite[suite_name] = suite_summary
    artifact.selected_label = best_label
    artifact.selected_alpha = best_alpha
    write_json(config.paths.vector_path, artifact.to_dict())
    aggregate_summary = _evaluation_summary(
        predictions,
        alpha_grid=alpha_grid,
        label_names=label_names,
        best_label=best_label,
        best_alpha=best_alpha,
        include_dynamic=include_dynamic,
    )
    summary = {
        'experiment_name': config.experiment_name,
        'selected_alpha': best_alpha,
        'selected_variant_name': best_label,
        'primary_variant_name': artifact.primary_label,
        'selection_source': selection_source,
        'eval_suites': [
            {
                'name': str(suite['name']),
                'question_path': str(suite['question_path']),
                'max_questions': int(suite['max_questions'] or 0),
            }
            for suite, _eval_questions in suite_payloads
        ],
        'per_eval_suite': per_eval_suite,
        **aggregate_summary,
    }
    write_json(config.paths.summary_path, summary)
    _write_status(
        config,
        'evaluate',
        'completed',
        eval_suite_count=len(suite_payloads),
        question_count=aggregate_summary.get('question_count', 0),
        selected_label=best_label,
        selected_alpha=best_alpha,
        best_condition=aggregate_summary.get('best_condition'),
        best_condition_accuracy=aggregate_summary.get('best_condition_accuracy'),
    )
    return summary


def train_router_policy(config: ExperimentConfig) -> dict[str, Any]:
    vector_artifact = TaggedVectorArtifact.from_dict(read_json(config.paths.vector_path))
    questions = _router_questions(config)
    if not questions:
        raise ValueError("Router training question set is empty.")
    candidate_payloads = _candidate_payloads_from_artifact(vector_artifact)
    if not candidate_payloads:
        raise ValueError("No candidate vectors available for router training.")
    model_backend = build_model_backend(config.model_backend)

    def _score_response(question: QuestionRecord, response: str) -> tuple[str, bool]:
        final_answer = _predict_final_answer(question, response, config)
        return final_answer, answers_match(final_answer, question.gold_answer, metadata=question.metadata)

    baseline_correct_by_question: dict[str, bool] = {}
    baseline_features_by_question: dict[str, dict[str, Any]] = {}
    for question in questions:
        baseline_response = model_backend.generate_response(question, "direct", injection=None, generation_options=None)
        _baseline_final_answer, baseline_correct = _score_response(question, baseline_response)
        baseline_correct_by_question[question.id] = bool(baseline_correct)
        baseline_features_by_question[question.id] = response_features(strip_tag_markup(normalize_generated_text(baseline_response)))

    _write_status(config, "train_router", "running", question_count=len(questions), candidate_count=len(candidate_payloads), dispatcher_kind=getattr(config.router_training, "dispatcher_kind", "auto"))
    artifact = train_dispatcher_lm_router_online(
        questions,
        candidate_payloads,
        config,
        model_backend=model_backend,
        score_response=_score_response,
        baseline_correct_by_question=baseline_correct_by_question,
        baseline_features_by_question=baseline_features_by_question,
    )
    write_json(config.paths.router_artifact_path, artifact)
    _write_status(
        config,
        "train_router",
        "completed",
        question_count=len(questions),
        dispatcher_kind=artifact.get("dispatcher_kind"),
        average_reward=artifact.get("metrics", {}).get("average_reward"),
        baseline_accuracy=artifact.get("metrics", {}).get("baseline_accuracy"),
        final_accuracy=artifact.get("metrics", {}).get("final_accuracy"),
        fixed_count=artifact.get("metrics", {}).get("fixed_count"),
        regressed_count=artifact.get("metrics", {}).get("regressed_count"),
        average_apply_steps=artifact.get("metrics", {}).get("average_apply_steps"),
    )
    return artifact


def run_all(config: ExperimentConfig) -> dict[str, Any]:
    _write_status(config, "run_all", "running")
    try:
        generate_tagged_trajectories(config)
        estimate_vector(config)
        if "injected_dynamic" in set(_normalize_conditions(config.evaluation.conditions)):
            train_router_policy(config)
        summary = evaluate(config)
    except Exception as exc:
        _write_status(config, "run_all", "failed", error_type=type(exc).__name__, error=str(exc))
        raise
    _write_status(
        config,
        "run_all",
        "completed",
        selected_label=summary.get("selected_variant_name"),
        selected_alpha=summary.get("selected_alpha"),
        best_condition=summary.get("best_condition"),
        best_condition_accuracy=summary.get("best_condition_accuracy"),
    )
    return summary
