from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def _extract_boxed_answer(text: str) -> str:
    import re

    match = re.findall(r"\\boxed\{([^}]+)\}", text)
    if match:
        return match[-1].strip()
    return text.strip()


def _normalize_aime_row(
    *,
    item_id: str,
    problem: str,
    answer: str,
    dataset_name: str,
    split_name: str,
    year: int,
    url: str = "",
    solution: str = "",
) -> dict[str, Any]:
    return {
        "id": f"aime{year}_{item_id}",
        "question": problem,
        "gold_answer": answer,
        "task_bucket": f"AIME{year}",
        "metadata": {
            "source_dataset": dataset_name,
            "source_split": split_name,
            "year": year,
            "url": url,
            "solution": solution,
            "original_id": item_id,
        },
    }


def _load_aime24_rows() -> list[dict[str, Any]]:
    candidates = [
        ("arianhosseini/aime24", "test"),
        ("math-ai/aime24", "test"),
    ]
    last_error: Exception | None = None
    for dataset_name, split_name in candidates:
        try:
            dataset = load_dataset(dataset_name)
            split = dataset[split_name]
            rows: list[dict[str, Any]] = []
            for item in split:
                answer = str(item.get("answer") or _extract_boxed_answer(str(item.get("solution", "")))).strip()
                problem = str(item.get("question") or item.get("problem") or "").strip()
                if not problem or not answer:
                    continue
                item_id = str(item.get("id"))
                rows.append(
                    _normalize_aime_row(
                        item_id=item_id,
                        problem=problem,
                        answer=answer,
                        dataset_name=dataset_name,
                        split_name=split_name,
                        year=2024,
                        url=str(item.get("url", "")),
                        solution=str(item.get("solution", "")),
                    )
                )
            if rows:
                return rows
        except Exception as exc:  # pragma: no cover - exercised by live dataset fetches
            last_error = exc
    if last_error is not None:
        raise RuntimeError(f"Unable to load AIME24 from Hugging Face: {last_error}") from last_error
    raise RuntimeError("Unable to load AIME24 from Hugging Face")


def _load_aime23_rows() -> list[dict[str, Any]]:
    dataset_name = "extraordinarylab/aime23"
    split_name = "test"
    dataset = load_dataset(dataset_name)
    split = dataset[split_name]
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(split, start=1):
        problem = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if not problem or not answer:
            continue
        rows.append(
            _normalize_aime_row(
                item_id=str(index),
                problem=problem,
                answer=answer,
                dataset_name=dataset_name,
                split_name=split_name,
                year=2023,
            )
        )
    return rows


def _choice_metadata(choices: list[str]) -> list[dict[str, str]]:
    labels = ["A", "B", "C", "D"]
    return [{"label": label, "text": text} for label, text in zip(labels, choices)]


def _format_gpqa_question(prompt: str, choices: list[str]) -> str:
    parts = [prompt.strip(), "", "Options:"]
    for label, choice in zip(["A", "B", "C", "D"], choices):
        parts.append(f"{label}. {choice}")
    return "\n".join(parts).strip()


def _load_gpqa_rows() -> list[dict[str, Any]]:
    candidates: list[tuple[str, dict[str, Any], str]] = [
        ("Idavidrein/gpqa", {"data_files": "gpqa_diamond.csv"}, "train"),
        ("casimiir/gpqa", {}, "test"),
    ]
    last_error: Exception | None = None
    for dataset_name, kwargs, split_name in candidates:
        try:
            dataset = load_dataset(dataset_name, **kwargs)
            split = dataset[split_name]
            rows: list[dict[str, Any]] = []
            for item in split:
                choices = [str(choice).strip() for choice in item.get("choices", [])]
                answer = str(item.get("answer", "")).strip().upper()
                if len(choices) != 4 or answer not in {"A", "B", "C", "D"}:
                    continue
                question = str(item.get("question", "")).strip()
                rows.append(
                    {
                        "id": str(item.get("id")),
                        "question": _format_gpqa_question(question, choices),
                        "gold_answer": answer,
                        "task_bucket": "GPQA|diamond",
                        "metadata": {
                            "source_dataset": dataset_name,
                            "source_split": split_name,
                            "question_format": "multiple_choice",
                            "choices": _choice_metadata(choices),
                            "answer_choice_text": choices[ord(answer) - ord("A")],
                            "subdomain": str(item.get("subdomain", "")),
                        },
                    }
                )
            if rows:
                return rows
        except Exception as exc:  # pragma: no cover - exercised by live dataset fetches
            last_error = exc
    if last_error is not None:
        raise RuntimeError(f"Unable to load GPQA from Hugging Face: {last_error}") from last_error
    raise RuntimeError("Unable to load GPQA from Hugging Face")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize eval datasets into local JSONL files.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["aime24", "gpqa"],
        choices=["aime24", "gpqa"],
        help="Datasets to prepare.",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets",
        help="Directory where normalized JSONL files should be written.",
    )
    parser.add_argument(
        "--aime-extra-years",
        nargs="*",
        type=int,
        default=[],
        help="Additional AIME years to merge into aime24_eval.jsonl.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    manifest: dict[str, dict[str, Any]] = {}

    if "aime24" in args.datasets:
        aime_rows = _load_aime24_rows()
        extra_year_loaders = {
            2023: _load_aime23_rows,
        }
        for year in args.aime_extra_years:
            loader = extra_year_loaders.get(year)
            if loader is None:
                raise ValueError(f"Unsupported extra AIME year: {year}")
            aime_rows.extend(loader())
        aime_path = output_dir / "aime24_eval.jsonl"
        _write_jsonl(aime_path, aime_rows)
        manifest["aime24"] = {"path": str(aime_path), "row_count": len(aime_rows)}

    if "gpqa" in args.datasets:
        gpqa_rows = _load_gpqa_rows()
        gpqa_path = output_dir / "gpqa_diamond_eval.jsonl"
        _write_jsonl(gpqa_path, gpqa_rows)
        manifest["gpqa"] = {"path": str(gpqa_path), "row_count": len(gpqa_rows)}

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
