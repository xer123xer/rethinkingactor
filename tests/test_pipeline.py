from __future__ import annotations

import json
import os
import shutil
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from rethinking.config import load_experiment_config
from rethinking.io_utils import read_json, read_jsonl
from rethinking.pipeline import _best_condition, estimate_vector, evaluate, generate_tagged_trajectories, run_all


SAMPLE_QUESTIONS = [
    {"id": "easy_1", "question": "What is 2 + 2?", "gold_answer": "4", "task_bucket": "easy/direct"},
    {
        "id": "multi_1",
        "question": "A store sells 3 notebooks for $6. If Mia buys 5 notebooks at the same rate, how much does she pay?",
        "gold_answer": "10",
        "task_bucket": "multi_step_arithmetic",
    },
]

TAG_LABELS = [
    "problem_understanding",
    "process_planning",
    "backtracking",
    "multi_view_verification",
    "hypothetical_reasoning",
]


class TaggedPipelineTest(unittest.TestCase):
    @contextmanager
    def _tempdir(self):
        path = Path(os.getcwd()) / f".tmp_pipeline_{uuid4().hex}"
        path.mkdir(parents=True, exist_ok=False)
        try:
            yield str(path)
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def _write_config(self, root: Path) -> Path:
        question_path = root / "questions.jsonl"
        trajectory_path = root / "artifacts" / "trajectories.jsonl"
        vector_path = root / "artifacts" / "vector.json"
        predictions_path = root / "artifacts" / "predictions.jsonl"
        summary_path = root / "artifacts" / "summary.json"
        config_path = root / "config.json"
        with question_path.open("w", encoding="utf-8") as handle:
            for row in SAMPLE_QUESTIONS:
                handle.write(json.dumps(row))
                handle.write("\n")

        payload = {
            "experiment_name": "tagged_pipeline_test",
            "generator": {"kind": "mock", "samples_per_question": 1, "seed": 11},
            "teacher_generator": None,
            "model_backend": {"kind": "mock", "model_name": "mock-reasoner", "layer_index": 0},
            "sae": {"kind": "identity", "input_dim": 16, "latent_dim": 16},
            "paths": {
                "pair_path": str(root / "artifacts" / "deprecated_pairs.jsonl"),
                "trajectory_path": str(trajectory_path),
                "tuning_question_path": str(question_path),
                "eval_question_path": str(question_path),
                "vector_path": str(vector_path),
                "predictions_path": str(predictions_path),
                "summary_path": str(summary_path),
            },
            "vector": {
                "tag_labels": TAG_LABELS,
                "latent_top_k": 20,
                "span_window_tolerance": 8,
                "require_boxed_final_answer": True,
                "layer_indices": [0],
            },
            "evaluation": {
                "alpha_grid": [0.5],
                "primary_alpha": 0.5,
                "conditions": ["base", "injected_static"],
            },
        }
        config_path.write_text(json.dumps(payload), encoding="utf-8")
        return config_path

    def test_generate_tagged_trajectories_writes_spans_and_negative_windows(self) -> None:
        with self._tempdir() as tmpdir:
            config = load_experiment_config(self._write_config(Path(tmpdir)))
            trajectories = generate_tagged_trajectories(config)
            self.assertEqual(len(trajectories), len(SAMPLE_QUESTIONS))
            first = trajectories[0]
            self.assertTrue(first.format_valid)
            self.assertTrue(first.response.endswith(f"\\boxed{{{SAMPLE_QUESTIONS[0]['gold_answer']}}}"))
            self.assertTrue(all(label in first.tagged_spans for label in TAG_LABELS))
            self.assertTrue(
                any(
                    span.get("negative_start") is not None and span.get("negative_text")
                    for spans in first.tagged_spans.values()
                    for span in spans
                )
            )
            rows = read_jsonl(config.paths.trajectory_path)
            self.assertEqual(
                set(rows[0]),
                {"id", "response", "format_valid", "tagged_spans", "cache_signature"},
            )

    def test_estimate_vector_builds_per_label_sae_artifact(self) -> None:
        with self._tempdir() as tmpdir:
            config = load_experiment_config(self._write_config(Path(tmpdir)))
            generate_tagged_trajectories(config)
            artifact = estimate_vector(config)
            self.assertEqual(artifact.extraction_space, "sae_latent")
            self.assertEqual(set(TAG_LABELS), set(artifact.label_vectors))
            for payload in artifact.label_vectors.values():
                self.assertGreater(payload["relevant_count"], 0)
                self.assertGreater(payload["irrelevant_count"], 0)
                self.assertEqual(payload["top_k"], 20)
                self.assertLessEqual(len(payload["latent_diff_top_indices"]), 16)
                self.assertTrue(all(value > 0.0 for value in payload["latent_diff_top_values"]))
                self.assertEqual(len(payload["decoded_vector"]), 16)
                self.assertEqual(payload["candidate_top_k"], 50)
                self.assertEqual(payload["feature_selection_method"], "reason_score_coverage_stability_purity")
                self.assertEqual(payload["feature_min_coverage"], 0.05)
                self.assertTrue(payload["candidate_features"])
                self.assertEqual(payload["selected_feature_count"], len(payload["selected_features"]))
                self.assertEqual(len(payload["latent_diff_top_indices"]), payload["selected_feature_count"])
                self.assertTrue(all(item["validation_effective"] for item in payload["selected_features"]))
                self.assertTrue(all("reason_score" in item for item in payload["candidate_features"]))
                self.assertTrue(all("light_score" in item for item in payload["candidate_features"]))
                self.assertTrue(all(item["coverage"] >= 0.05 for item in payload["candidate_features"]))

    def test_run_all_evaluates_with_selected_label(self) -> None:
        with self._tempdir() as tmpdir:
            config = load_experiment_config(self._write_config(Path(tmpdir)))
            summary = run_all(config)
            self.assertIn(summary["selected_variant_name"], TAG_LABELS)
            self.assertEqual(summary["selected_alpha"], 0.5)
            self.assertIn(summary["best_condition"], summary["overall"])
            self.assertEqual(summary["overall"]["base"]["count"], len(SAMPLE_QUESTIONS))
            self.assertEqual(summary["overall"]["injected_static"]["count"], len(SAMPLE_QUESTIONS))
            self.assertIn("by_task_bucket", summary)
            self.assertIn("alpha_scores", summary)
            self.assertIn("verification_rate", summary["overall"]["injected_static"])

    def test_evaluate_supports_multiple_eval_suites(self) -> None:
        with self._tempdir() as tmpdir:
            root = Path(tmpdir)
            config_path = self._write_config(root)
            suite_two_path = root / "questions_two.jsonl"
            with suite_two_path.open("w", encoding="utf-8") as handle:
                for row in SAMPLE_QUESTIONS[:1]:
                    handle.write(json.dumps({**row, "id": f"suite2::{row['id']}"}))
                    handle.write("\n")

            payload = json.loads(config_path.read_text(encoding="utf-8"))
            payload["evaluation"]["eval_suites"] = [
                {"name": "suite_one", "question_path": str(root / "questions.jsonl"), "max_questions": 1},
                {"name": "suite_two", "question_path": str(suite_two_path), "max_questions": 1},
            ]
            config_path.write_text(json.dumps(payload), encoding="utf-8")

            config = load_experiment_config(config_path)
            summary = run_all(config)
            self.assertIn("per_eval_suite", summary)
            self.assertEqual(set(summary["per_eval_suite"]), {"suite_one", "suite_two"})
            self.assertEqual(summary["per_eval_suite"]["suite_one"]["question_count"], 1)
            self.assertEqual(summary["per_eval_suite"]["suite_two"]["question_count"], 1)
            self.assertEqual(summary["overall"]["base"]["count"], 2)
            prediction_rows = read_jsonl(config.paths.predictions_path)
            self.assertEqual({row["eval_suite_name"] for row in prediction_rows}, {"suite_one", "suite_two"})

    def test_evaluate_uses_deterministic_generation_options(self) -> None:
        with self._tempdir() as tmpdir:
            config = load_experiment_config(self._write_config(Path(tmpdir)))
            generate_tagged_trajectories(config)
            estimate_vector(config)
            captured_options: list[dict[str, object] | None] = []

            class StubBackend:
                def generate_response(self, question, mode, injection=None, generation_options=None):
                    captured_options.append(dict(generation_options or {}))
                    return f"\\boxed{{{question.gold_answer}}}"

            with patch("rethinking.pipeline.build_model_backend", return_value=StubBackend()):
                summary = evaluate(config)

            self.assertEqual(summary["overall"]["base"]["count"], len(SAMPLE_QUESTIONS))
            self.assertTrue(captured_options)
            self.assertTrue(all(options.get("temperature") == 0.0 for options in captured_options if options is not None))
            self.assertTrue(all(options.get("top_p") == 1.0 for options in captured_options if options is not None))
            self.assertTrue(all(options.get("do_sample") is False for options in captured_options if options is not None))

    def test_run_all_trains_dispatcher_for_dynamic_condition(self) -> None:
        with self._tempdir() as tmpdir:
            root = Path(tmpdir)
            config_path = self._write_config(root)
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            payload["model_backend"]["injection_token_policy"] = "step_boundary"
            payload["evaluation"]["conditions"] = ["base", "injected_static", "injected_dynamic"]
            payload["router_training"] = {
                "alpha_grid": [0.0, 0.5],
                "max_questions": 2,
                "train_epochs": 2,
                "hidden_dim": 8,
                "train_ratio": 0.5,
            }
            config_path.write_text(json.dumps(payload), encoding="utf-8")

            config = load_experiment_config(config_path)
            summary = run_all(config)
            self.assertIn("injected_dynamic", summary["overall"])
            self.assertTrue(Path(config.paths.router_artifact_path).exists())
            self.assertTrue(Path(config.paths.routing_trace_path).exists())
            router_artifact = read_json(config.paths.router_artifact_path)
            self.assertEqual(router_artifact["type"], "dispatcher_lm_policy")
            self.assertEqual(router_artifact["policy_family"], "strategy_allocator")
            self.assertEqual(router_artifact["strategy_weight_mode"], "softmax")
            self.assertEqual(router_artifact["training_mode"], "online_reinforce")
            self.assertIn("intervention_strength", router_artifact)
            self.assertIn("reward_terms", router_artifact)
            self.assertTrue(router_artifact["reward_terms"]["step_process_shaping"])
            self.assertEqual(router_artifact["reward_terms"]["process_reward_mode"], "feature_delta_with_terminal_bonus")
            self.assertEqual(router_artifact["reward_terms"]["final_correct_delta"], 1.0)
            self.assertEqual(router_artifact["reward_terms"]["reward_discount"], 1.0)
            self.assertIn("average_reward", router_artifact["metrics"])
            self.assertIn("average_step_reward", router_artifact["metrics"])
            self.assertIn("average_probability_reward", router_artifact["metrics"])
            self.assertIn("average_kl_penalty", router_artifact["metrics"])
            self.assertTrue(Path(router_artifact["weights_path"]).exists())
            self.assertTrue(Path(router_artifact["training_trace_path"]).exists())
            training_trace_rows = read_jsonl(router_artifact["training_trace_path"])
            self.assertTrue(training_trace_rows)
            self.assertTrue(all("step_reward" in row for row in training_trace_rows))
            self.assertTrue(all("discounted_return" in row for row in training_trace_rows))
            self.assertTrue(all("step_terminal_reward" in row for row in training_trace_rows))
            self.assertTrue(all("step_probability_reward" in row for row in training_trace_rows))
            self.assertTrue(all("step_kl_penalty" in row for row in training_trace_rows))
            trace_rows = read_jsonl(config.paths.routing_trace_path)
            self.assertTrue(any("strategy_weights" in row for row in trace_rows))
            first_strategy_row = next(row for row in trace_rows if row.get("strategy_weights"))
            self.assertAlmostEqual(
                sum(float(item["weight"]) for item in first_strategy_row["strategy_weights"]),
                1.0,
                places=5,
            )
            self.assertIn(summary["best_condition"], summary["overall"])

    def test_best_condition_prefers_dynamic_when_accuracy_is_highest(self) -> None:
        best_condition, best_accuracy = _best_condition(
            {
                "base": {"count": 10, "accuracy": 0.4},
                "injected_static": {"count": 10, "accuracy": 0.7},
                "injected_dynamic": {"count": 10, "accuracy": 0.9},
            }
        )
        self.assertEqual(best_condition, "injected_dynamic")
        self.assertEqual(best_accuracy, 0.9)

    def test_best_condition_breaks_accuracy_ties_in_favor_of_dynamic(self) -> None:
        best_condition, best_accuracy = _best_condition(
            {
                "base": {"count": 10, "accuracy": 0.9},
                "injected_static": {"count": 10, "accuracy": 0.9},
                "injected_dynamic": {"count": 10, "accuracy": 0.9},
            }
        )
        self.assertEqual(best_condition, "injected_dynamic")
        self.assertEqual(best_accuracy, 0.9)


if __name__ == "__main__":
    unittest.main()
