from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import unittest
from contextlib import contextmanager
from unittest.mock import patch
from uuid import uuid4

from rethinking.config import load_experiment_config
from rethinking.schemas import QuestionRecord
from rethinking.train_mix import prepare_train_mix


class TrainMixTests(unittest.TestCase):
    @contextmanager
    def _tempdir(self):
        path = Path(os.getcwd()) / f".tmp_train_mix_{uuid4().hex}"
        path.mkdir(parents=True, exist_ok=False)
        try:
            yield str(path)
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def _write_config(self, root: Path, payload: dict) -> Path:
        config_path = root / "config.json"
        config_path.write_text(json.dumps(payload), encoding="utf-8")
        return config_path

    def test_load_experiment_config_reads_train_mix_block(self) -> None:
        with self._tempdir() as tmpdir:
            root = Path(tmpdir)
            artifacts = root / "artifacts"
            datasets = root / "datasets"
            question_path = datasets / "questions.jsonl"
            question_path.parent.mkdir(parents=True, exist_ok=True)
            question_path.write_text(
                json.dumps(
                    {
                        "id": "q1",
                        "question": "1+1?",
                        "gold_answer": "2",
                        "task_bucket": "math",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            payload = {
                "experiment_name": "train_mix_config",
                "generator": {"kind": "mock"},
                "teacher_generator": {"kind": "mock"},
                "model_backend": {"kind": "mock", "model_name": "mock"},
                "sae": {"kind": "identity"},
                "paths": {
                    "pair_path": str(artifacts / "pairs.jsonl"),
                    "trajectory_path": str(artifacts / "traj.jsonl"),
                    "tuning_question_path": str(question_path),
                    "eval_question_path": str(question_path),
                    "vector_path": str(artifacts / "vector.json"),
                    "predictions_path": str(artifacts / "predictions.jsonl"),
                    "summary_path": str(artifacts / "summary.json"),
                },
                "train_mix": {
                    "output_all_path": str(datasets / "mix_all.jsonl"),
                    "output_balanced_path": str(datasets / "mix_balanced.jsonl"),
                    "manifest_path": str(datasets / "mix_manifest.json"),
                    "max_per_source": {"gsm8k": 10},
                    "allow_gsm8k_fallback_tuning": False,
                },
            }
            config = load_experiment_config(self._write_config(root, payload))
            self.assertEqual(config.train_mix.output_all_path, str((datasets / "mix_all.jsonl").resolve()))
            self.assertEqual(config.train_mix.max_per_source["gsm8k"], 10)
            self.assertFalse(config.train_mix.allow_gsm8k_fallback_tuning)

    def test_prepare_train_mix_writes_all_balanced_and_manifest(self) -> None:
        with self._tempdir() as tmpdir:
            root = Path(tmpdir)
            artifacts = root / "artifacts"
            datasets = root / "datasets"
            question_path = datasets / "questions.jsonl"
            question_path.parent.mkdir(parents=True, exist_ok=True)
            question_path.write_text(
                json.dumps(
                    {
                        "id": "q1",
                        "question": "1+1?",
                        "gold_answer": "2",
                        "task_bucket": "math",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            payload = {
                "experiment_name": "train_mix_prepare",
                "generator": {"kind": "mock"},
                "teacher_generator": {"kind": "mock"},
                "model_backend": {"kind": "mock", "model_name": "mock"},
                "sae": {"kind": "identity"},
                "paths": {
                    "pair_path": str(artifacts / "pairs.jsonl"),
                    "trajectory_path": str(artifacts / "traj.jsonl"),
                    "tuning_question_path": str(question_path),
                    "eval_question_path": str(question_path),
                    "vector_path": str(artifacts / "vector.json"),
                    "predictions_path": str(artifacts / "predictions.jsonl"),
                    "summary_path": str(artifacts / "summary.json"),
                },
                "train_mix": {
                    "output_all_path": str(datasets / "train_mix_all.jsonl"),
                    "output_balanced_path": str(datasets / "train_mix_balanced.jsonl"),
                    "manifest_path": str(datasets / "train_mix_manifest.json"),
                },
            }
            config = load_experiment_config(self._write_config(root, payload))

            gsm8k_records = [
                QuestionRecord(
                    id="gsm8k_1",
                    question="Shared question",
                    gold_answer="42",
                    task_bucket="gsm8k",
                    metadata={"source_dataset_group": "gsm8k"},
                ),
                QuestionRecord(
                    id="gsm8k_2",
                    question="Unique gsm8k",
                    gold_answer="2",
                    task_bucket="gsm8k",
                    metadata={"source_dataset_group": "gsm8k"},
                ),
            ]
            math_records = [
                QuestionRecord(
                    id="math_1",
                    question="Shared question",
                    gold_answer="42",
                    task_bucket="math",
                    metadata={"source_dataset_group": "math"},
                ),
                QuestionRecord(
                    id="math_2",
                    question="Unique math 1",
                    gold_answer="7",
                    task_bucket="math",
                    metadata={"source_dataset_group": "math"},
                ),
                QuestionRecord(
                    id="math_3",
                    question="Unique math 2",
                    gold_answer="8",
                    task_bucket="math",
                    metadata={"source_dataset_group": "math"},
                ),
            ]
            aime_records = [
                QuestionRecord(
                    id="aime_1",
                    question="Unique aime",
                    gold_answer="9",
                    task_bucket="aime",
                    metadata={"source_dataset_group": "aime25"},
                ),
            ]
            gpqa_records = [
                QuestionRecord(
                    id="gpqa_1",
                    question="Unique gpqa 1",
                    gold_answer="A",
                    task_bucket="gpqa",
                    metadata={"source_dataset_group": "gpqa"},
                ),
                QuestionRecord(
                    id="gpqa_2",
                    question="Unique gpqa 2",
                    gold_answer="B",
                    task_bucket="gpqa",
                    metadata={"source_dataset_group": "gpqa"},
                ),
            ]

            with (
                patch(
                    "rethinking.train_mix._load_gsm8k_train_records",
                    return_value=(gsm8k_records, {"source_dataset_group": "gsm8k"}),
                ),
                patch(
                    "rethinking.train_mix._load_math_train_records",
                    return_value=(math_records, {"source_dataset_group": "math"}),
                ),
                patch(
                    "rethinking.train_mix._load_aime25_train_records",
                    return_value=(aime_records, {"source_dataset_group": "aime25"}),
                ),
                patch(
                    "rethinking.train_mix._load_gpqa_train_records",
                    return_value=(gpqa_records, {"source_dataset_group": "gpqa"}),
                ),
            ):
                manifest = prepare_train_mix(config)

            all_rows = [
                json.loads(line)
                for line in Path(config.train_mix.output_all_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            balanced_rows = [
                json.loads(line)
                for line in Path(config.train_mix.output_balanced_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            self.assertEqual(manifest["all_count"], 7)
            self.assertEqual(manifest["balanced_count"], 4)
            self.assertEqual(manifest["balanced_per_source"], 1)
            self.assertEqual(manifest["duplicate_count"], 1)
            self.assertEqual(len(all_rows), 7)
            self.assertEqual(len(balanced_rows), 4)
            self.assertEqual(manifest["sources"]["math"]["deduped_count"], 2)
            self.assertEqual(manifest["sources"]["gpqa"]["balanced_count"], 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
