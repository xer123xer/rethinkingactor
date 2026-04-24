"""Download and normalize training datasets for the 300-question train mix.

Usage:
    python scripts/download_train_datasets.py
    python scripts/download_train_datasets.py --datasets math aime25 gpqa
    python scripts/download_train_datasets.py --output-dir datasets

Downloads:
    math_train.jsonl   — EleutherAI/hendrycks_math, all 7 subjects, train split
    aime25_train.jsonl — math-ai/aime25, test split (the AIME 2025 problems)
    gpqa_train.jsonl   — zekeZZ/gpqa_all (gpqa-all config), train split
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]

CHOICE_LABELS = ["A", "B", "C", "D"]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _extract_boxed_answer(text: str) -> str:
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    return matches[-1].strip() if matches else text.strip()


def download_math(output_dir: Path) -> dict[str, Any]:
    """Download hendrycks_math train split across all 7 subjects."""
    rows: list[dict[str, Any]] = []
    for subject in MATH_SUBJECTS:
        print(f"  Downloading math/{subject} train …")
        dataset = load_dataset("EleutherAI/hendrycks_math", subject, split="train")
        for index, item in enumerate(dataset):
            solution = str(item["solution"])
            answer = _extract_boxed_answer(solution)
            if not answer:
                continue
            math_type = str(item.get("type", subject)).strip()
            level_text = str(item.get("level", "unknown")).strip()
            level_match = re.search(r"(\d+)", level_text)
            normalized_level = f"level_{level_match.group(1)}" if level_match else level_text.lower().replace(" ", "_")
            rows.append({
                "id": f"math_train::{subject}::{index}",
                "question": str(item["problem"]).strip(),
                "gold_answer": answer,
                "task_bucket": f"{math_type}|{normalized_level}",
                "metadata": {
                    "source_dataset": "EleutherAI/hendrycks_math",
                    "source_split": "train",
                    "source_dataset_group": "math",
                    "source_config": subject,
                    "subject": math_type,
                    "level": level_text,
                    "solution": solution,
                },
            })
    path = output_dir / "math_train.jsonl"
    _write_jsonl(path, rows)
    print(f"  Saved {len(rows)} math records → {path}")
    return {"path": str(path), "row_count": len(rows)}


def download_aime25(output_dir: Path) -> dict[str, Any]:
    """Download AIME 2025 problems (math-ai/aime25, test split)."""
    print("  Downloading aime25 …")
    dataset = load_dataset("math-ai/aime25", split="test")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(dataset):
        question = str(item.get("question") or item.get("problem", "")).strip()
        if not question:
            print(f"  Warning: aime25 record {index} has no question text, skipping.")
            continue
        record_id = str(item.get("id", f"aime25_{index}"))
        rows.append({
            "id": f"aime25::{record_id}",
            "question": question,
            "gold_answer": str(item["answer"]).strip(),
            "task_bucket": "AIME2025",
            "metadata": {
                "source_dataset": "math-ai/aime25",
                "source_split": "test",
                "source_dataset_group": "aime25",
                "original_id": record_id,
            },
        })
    path = output_dir / "aime25_train.jsonl"
    _write_jsonl(path, rows)
    print(f"  Saved {len(rows)} aime25 records → {path}")
    return {"path": str(path), "row_count": len(rows)}


def download_gpqa(output_dir: Path) -> dict[str, Any]:
    """Download GPQA training data (zekeZZ/gpqa_all, gpqa-all config, train split)."""
    print("  Downloading gpqa …")
    dataset = load_dataset("zekeZZ/gpqa_all", "gpqa-all", split="train")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(dataset):
        choices = [str(c).strip() for c in list(item["choices"])]
        answer_index = int(item["answer"])
        if answer_index < 0 or answer_index >= len(choices):
            print(f"  Warning: gpqa record {index} has invalid answer index {answer_index}, skipping.")
            continue
        gold_label = CHOICE_LABELS[answer_index]
        question = str(item["question"]).strip()
        option_lines = "\n".join(f"{label}. {choice}" for label, choice in zip(CHOICE_LABELS, choices))
        formatted_question = f"{question}\n\nOptions:\n{option_lines}"
        rows.append({
            "id": f"gpqa::gpqa-all::{index}",
            "question": formatted_question,
            "gold_answer": gold_label,
            "task_bucket": "GPQA|main",
            "metadata": {
                "source_dataset": "zekeZZ/gpqa_all",
                "source_split": "train",
                "source_dataset_group": "gpqa",
                "source_config": "gpqa-all",
                "question_format": "multiple_choice",
                "choices": [{"label": label, "text": c} for label, c in zip(CHOICE_LABELS, choices)],
                "answer_choice_text": choices[answer_index],
                "subdomain": str(item.get("Subdomain", "")).strip(),
            },
        })
    path = output_dir / "gpqa_train.jsonl"
    _write_jsonl(path, rows)
    print(f"  Saved {len(rows)} gpqa records → {path}")
    return {"path": str(path), "row_count": len(rows)}


_LOADERS = {
    "math": download_math,
    "aime25": download_aime25,
    "gpqa": download_gpqa,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download training datasets (math, aime25, gpqa) and save as local JSONL files."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["math", "aime25", "gpqa"],
        choices=list(_LOADERS),
        help="Datasets to download (default: all three).",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets",
        help="Directory to write JSONL files into (default: datasets/).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    manifest: dict[str, Any] = {}

    for name in args.datasets:
        print(f"[{name}]")
        manifest[name] = _LOADERS[name](output_dir)

    print("\nDownload complete:")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
