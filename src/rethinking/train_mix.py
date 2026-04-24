from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from rethinking.config import ExperimentConfig
from rethinking.io_utils import read_jsonl, write_json, write_jsonl
from rethinking.metrics import extract_final_answer
from rethinking.schemas import QuestionRecord


SOURCE_ORDER = ["gsm8k", "math", "aime25", "gpqa"]
CHOICE_LABELS = ["A", "B", "C", "D"]


def _load_dataset(*args, **kwargs):
    from datasets import load_dataset

    return load_dataset(*args, **kwargs)


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _merge_metadata(existing: dict[str, Any] | None, **updates: Any) -> dict[str, Any]:
    merged = dict(existing or {})
    for key, value in updates.items():
        if value is None:
            continue
        merged[key] = value
    return merged


def _apply_limit(records: list[QuestionRecord], limit: int) -> list[QuestionRecord]:
    if limit <= 0 or limit >= len(records):
        return records
    return records[:limit]


def _fallback_gsm8k_tuning_path(config: ExperimentConfig) -> Path:
    output_all_path = Path(config.train_mix.output_all_path or "datasets/train_mix_all.jsonl")
    return output_all_path.with_name("gsm8k_tuning.jsonl")


def _extract_required_answer(text: str, *, dataset_name: str, record_id: str) -> str:
    answer = extract_final_answer(text)
    if answer:
        return answer
    raise ValueError(f"Could not extract final answer for {dataset_name} record {record_id}")


def _load_gsm8k_train_records(config: ExperimentConfig) -> tuple[list[QuestionRecord], dict[str, Any]]:
    mix = config.train_mix
    try:
        dataset = _load_dataset(mix.gsm8k_source, mix.gsm8k_config, split="train")
        records = [
            QuestionRecord(
                id=f"gsm8k_train_{index}",
                question=str(row["question"]).strip(),
                gold_answer=_extract_required_answer(
                    str(row["answer"]),
                    dataset_name=mix.gsm8k_source,
                    record_id=f"train:{index}",
                ),
                task_bucket="multi_step_arithmetic",
                metadata={
                    "source_dataset": mix.gsm8k_source,
                    "source_split": "train",
                    "source_dataset_group": "gsm8k",
                    "source_config": mix.gsm8k_config,
                },
            )
            for index, row in enumerate(dataset)
        ]
        return records, {
            "source_dataset": mix.gsm8k_source,
            "source_split": "train",
            "source_dataset_group": "gsm8k",
            "fallback_used": False,
        }
    except Exception as exc:
        if not mix.allow_gsm8k_fallback_tuning:
            raise
        fallback_path = _fallback_gsm8k_tuning_path(config)
        if not fallback_path.exists():
            raise RuntimeError(
                f"Failed to load GSM8K train split and no fallback file exists at {fallback_path}"
            ) from exc
        rows = read_jsonl(fallback_path)
        records = [
            QuestionRecord(
                id=str(row["id"]),
                question=str(row["question"]),
                gold_answer=str(row["gold_answer"]),
                task_bucket=str(row.get("task_bucket", "multi_step_arithmetic")),
                metadata=_merge_metadata(
                    row.get("metadata"),
                    source_dataset="local:gsm8k_tuning",
                    source_split="fallback_tuning",
                    source_dataset_group="gsm8k",
                ),
            )
            for row in rows
        ]
        return records, {
            "source_dataset": "local:gsm8k_tuning",
            "source_split": "fallback_tuning",
            "source_dataset_group": "gsm8k",
            "fallback_used": True,
        }


def _normalize_math_level(level_text: str) -> str:
    match = re.search(r"(\d+)", level_text)
    if not match:
        return level_text.strip().lower().replace(" ", "_")
    return f"level_{match.group(1)}"


def _load_math_train_records(config: ExperimentConfig) -> tuple[list[QuestionRecord], dict[str, Any]]:
    mix = config.train_mix
    records: list[QuestionRecord] = []
    for subject in mix.math_subjects:
        dataset = _load_dataset(mix.math_source, subject, split="train")
        for index, row in enumerate(dataset):
            solution = str(row["solution"])
            gold_answer = _extract_required_answer(
                solution,
                dataset_name=mix.math_source,
                record_id=f"{subject}:{index}",
            )
            math_type = str(row.get("type", subject)).strip()
            level_text = str(row.get("level", "unknown")).strip()
            records.append(
                QuestionRecord(
                    id=f"math_train::{subject}::{index}",
                    question=str(row["problem"]).strip(),
                    gold_answer=gold_answer,
                    task_bucket=f"{math_type}|{_normalize_math_level(level_text)}",
                    metadata={
                        "source_dataset": mix.math_source,
                        "source_split": "train",
                        "source_dataset_group": "math",
                        "source_config": subject,
                        "subject": math_type,
                        "level": level_text,
                        "solution": solution,
                    },
                )
            )
    return records, {
        "source_dataset": mix.math_source,
        "source_split": "train",
        "source_dataset_group": "math",
        "configs": list(mix.math_subjects),
    }


def _load_aime25_train_records(config: ExperimentConfig) -> tuple[list[QuestionRecord], dict[str, Any]]:
    mix = config.train_mix
    dataset = _load_dataset(mix.aime_source, split=mix.aime_split)
    records: list[QuestionRecord] = []
    for index, row in enumerate(dataset):
        question = str(row.get("question", row.get("problem", ""))).strip()
        if not question:
            raise ValueError(f"{mix.aime_source} record {index} is missing question text")
        record_id = str(row.get("id", f"aime25_{index}"))
        records.append(
            QuestionRecord(
                id=f"aime25::{record_id}",
                question=question,
                gold_answer=str(row["answer"]).strip(),
                task_bucket="AIME2025",
                metadata={
                    "source_dataset": mix.aime_source,
                    "source_split": mix.aime_split,
                    "source_dataset_group": "aime25",
                    "original_id": record_id,
                },
            )
        )
    return records, {
        "source_dataset": mix.aime_source,
        "source_split": mix.aime_split,
        "source_dataset_group": "aime25",
    }


def _build_choice_prompt(question: str, choices: list[str]) -> str:
    option_lines = [f"{label}. {choice}" for label, choice in zip(CHOICE_LABELS, choices)]
    return f"{question}\n\nOptions:\n" + "\n".join(option_lines)


def _load_gpqa_train_records(config: ExperimentConfig) -> tuple[list[QuestionRecord], dict[str, Any]]:
    mix = config.train_mix
    dataset = _load_dataset(mix.gpqa_source, mix.gpqa_config, split="train")
    records: list[QuestionRecord] = []
    for index, row in enumerate(dataset):
        choices = [str(choice).strip() for choice in list(row["choices"])]
        answer_index = int(row["answer"])
        if answer_index < 0 or answer_index >= len(choices):
            raise ValueError(f"{mix.gpqa_source} record {index} has invalid answer index {answer_index}")
        gold_label = CHOICE_LABELS[answer_index]
        formatted_choices = [
            {"label": label, "text": choice}
            for label, choice in zip(CHOICE_LABELS, choices)
        ]
        records.append(
            QuestionRecord(
                id=f"gpqa::{mix.gpqa_config}::{index}",
                question=_build_choice_prompt(str(row["question"]).strip(), choices),
                gold_answer=gold_label,
                task_bucket="GPQA|main",
                metadata={
                    "source_dataset": mix.gpqa_source,
                    "source_split": "train",
                    "source_dataset_group": "gpqa",
                    "source_config": mix.gpqa_config,
                    "question_format": "multiple_choice",
                    "choices": formatted_choices,
                    "answer_choice_text": choices[answer_index],
                    "subdomain": str(row.get("Subdomain", "")).strip(),
                },
            )
        )
    return records, {
        "source_dataset": mix.gpqa_source,
        "source_split": "train",
        "source_dataset_group": "gpqa",
        "source_config": mix.gpqa_config,
    }


def _sorted_records(records: list[QuestionRecord]) -> list[QuestionRecord]:
    return sorted(records, key=lambda record: record.id)


def prepare_train_mix(config: ExperimentConfig) -> dict[str, Any]:
    loaders = {
        "gsm8k": _load_gsm8k_train_records,
        "math": _load_math_train_records,
        "aime25": _load_aime25_train_records,
        "gpqa": _load_gpqa_train_records,
    }
    raw_records_by_source: dict[str, list[QuestionRecord]] = {}
    manifest_sources: dict[str, dict[str, Any]] = {}

    default_tuning_per_source = {"gsm8k": 25, "math": 15, "aime25": 5, "gpqa": 5}
    tuning_per_source = {
        source_name: int(
            config.train_mix.tuning_per_source.get(source_name)
            or default_tuning_per_source.get(source_name, 0)
        )
        for source_name in SOURCE_ORDER
    }

    raw_tuning_by_source: dict[str, list[QuestionRecord]] = {}
    for source_name in SOURCE_ORDER:
        records, source_meta = loaders[source_name](config)
        records = _sorted_records(records)
        train_limit = int(config.train_mix.max_per_source.get(source_name, 0) or 0)
        limited_records = _apply_limit(records, train_limit)
        n_tuning = tuning_per_source[source_name]
        tuning_candidates = records[train_limit : train_limit + n_tuning] if n_tuning > 0 else []
        raw_records_by_source[source_name] = limited_records
        raw_tuning_by_source[source_name] = tuning_candidates
        manifest_sources[source_name] = {
            **source_meta,
            "raw_count": len(records),
            "limited_count": len(limited_records),
        }

    deduped_by_source: dict[str, list[QuestionRecord]] = {source_name: [] for source_name in SOURCE_ORDER}
    duplicates: list[dict[str, str]] = []
    seen_keys: dict[tuple[str, str], str] = {}
    for source_name in SOURCE_ORDER:
        for record in raw_records_by_source[source_name]:
            key = (_normalize_key(record.question), _normalize_key(record.gold_answer))
            existing_id = seen_keys.get(key)
            if existing_id is not None:
                duplicates.append(
                    {
                        "discarded_id": record.id,
                        "kept_id": existing_id,
                        "source_dataset_group": source_name,
                    }
                )
                continue
            seen_keys[key] = record.id
            deduped_by_source[source_name].append(record)

    empty_sources = [source_name for source_name, records in deduped_by_source.items() if not records]
    if empty_sources:
        raise ValueError(f"Cannot build train mix because these sources are empty: {empty_sources}")

    for source_name, records in deduped_by_source.items():
        manifest_sources[source_name]["deduped_count"] = len(records)

    tuning_records: list[QuestionRecord] = []
    tuning_seen_keys: dict[tuple[str, str], str] = dict(seen_keys)
    for source_name in SOURCE_ORDER:
        for record in raw_tuning_by_source[source_name]:
            key = (_normalize_key(record.question), _normalize_key(record.gold_answer))
            if key not in tuning_seen_keys:
                tuning_seen_keys[key] = record.id
                tuning_records.append(record)
        manifest_sources[source_name]["tuning_candidates"] = len(raw_tuning_by_source[source_name])

    all_records: list[QuestionRecord] = []
    for source_name in SOURCE_ORDER:
        all_records.extend(deduped_by_source[source_name])

    balanced_limit = min(len(records) for records in deduped_by_source.values())
    balanced_records: list[QuestionRecord] = []
    for source_name in SOURCE_ORDER:
        selected = deduped_by_source[source_name][:balanced_limit]
        manifest_sources[source_name]["balanced_count"] = len(selected)
        balanced_records.extend(selected)

    if not config.train_mix.output_all_path or not config.train_mix.output_balanced_path:
        raise ValueError("train_mix output paths must be configured")
    if not config.train_mix.manifest_path:
        raise ValueError("train_mix manifest path must be configured")

    write_jsonl(config.train_mix.output_all_path, [record.to_dict() for record in all_records])
    write_jsonl(
        config.train_mix.output_balanced_path,
        [record.to_dict() for record in balanced_records],
    )
    if config.train_mix.output_tuning_path:
        write_jsonl(
            config.train_mix.output_tuning_path,
            [record.to_dict() for record in tuning_records],
        )

    manifest = {
        "generated_at_utc": _utc_timestamp(),
        "experiment_name": config.experiment_name,
        "outputs": {
            "all_path": config.train_mix.output_all_path,
            "balanced_path": config.train_mix.output_balanced_path,
            "tuning_path": config.train_mix.output_tuning_path,
            "manifest_path": config.train_mix.manifest_path,
        },
        "all_count": len(all_records),
        "balanced_count": len(balanced_records),
        "tuning_count": len(tuning_records),
        "tuning_per_source": tuning_per_source,
        "balanced_per_source": balanced_limit,
        "duplicate_count": len(duplicates),
        "sources": manifest_sources,
        "duplicates_preview": duplicates[:20],
    }
    write_json(config.train_mix.manifest_path, manifest)
    return manifest
