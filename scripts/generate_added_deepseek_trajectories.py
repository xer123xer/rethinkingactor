from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rethinking.annotator import MockAnnotator
from rethinking.prompts import DEFAULT_TAG_LABELS, build_messages


API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-chat"
MAX_TOKENS = 4096
TEMPERATURE = 0.6
TOP_P = 1.0
TIMEOUT_SECONDS = 120


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def call_deepseek(question: str, api_key: str) -> str:
    payload = {
        "model": MODEL,
        "messages": build_messages(question, "direct"),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"DeepSeek HTTP error: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"DeepSeek request failed: {exc}") from exc
    try:
        return str(body["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected DeepSeek response: {body}") from exc


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set")

    dataset_path = ROOT / "datasets" / "train_mix_600_all.jsonl"
    trajectory_path = ROOT / "artifacts" / "deepseek8b_qwen3_actor_static_trajectories.jsonl"
    progress_path = ROOT / "artifacts" / "deepseek8b_qwen3_actor_static_added300_progress.jsonl"

    all_questions = load_jsonl(dataset_path)
    added_questions = all_questions[300:]
    if len(added_questions) != 300:
        raise SystemExit(f"Expected 300 added questions, found {len(added_questions)}")

    existing_trajectories = load_jsonl(trajectory_path)
    existing_ids = {str(row.get("id")) for row in existing_trajectories}
    progress_rows = load_jsonl(progress_path)
    progress_by_id = {str(row.get("id")): row for row in progress_rows}

    annotator = MockAnnotator()
    labels = list(DEFAULT_TAG_LABELS)
    generated = 0
    merged = 0
    skipped_existing = 0

    for index, question in enumerate(added_questions, start=300):
        question_id = str(question["id"])
        trajectory_id = f"{question_id}::direct::0"
        if trajectory_id in existing_ids:
            skipped_existing += 1
            continue

        cached = progress_by_id.get(trajectory_id)
        if cached is None:
            response = call_deepseek(str(question["question"]), api_key)
            cached = {
                "id": trajectory_id,
                "response": response,
                "format_valid": True,
                "tagged_spans": annotator.annotate(response, labels),
                "cache_signature": f"deepseek_chat_keyword::{question_id}",
                "source_question_id": question_id,
                "source_index": index,
            }
            append_jsonl(progress_path, cached)
            progress_by_id[trajectory_id] = cached
            generated += 1
            time.sleep(0.2)
        else:
            cached = dict(cached)
            cached["tagged_spans"] = annotator.annotate(str(cached.get("response", "")), labels)

        append_jsonl(trajectory_path, cached)
        existing_ids.add(trajectory_id)
        merged += 1
        print(json.dumps({"merged": merged, "generated": generated, "id": trajectory_id}, ensure_ascii=False), flush=True)

    print(
        json.dumps(
            {
                "done": True,
                "generated": generated,
                "merged": merged,
                "skipped_existing": skipped_existing,
                "trajectory_path": str(trajectory_path),
                "progress_path": str(progress_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
