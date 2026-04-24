from __future__ import annotations

import json
import os
import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from rethinking.report import _selected_vector_payload, load_summaries


class ReportTest(unittest.TestCase):
    @contextmanager
    def _tempdir(self):
        path = Path(os.getcwd()) / f".tmp_report_{uuid4().hex}"
        path.mkdir(parents=True, exist_ok=False)
        try:
            yield path
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def test_load_summaries_normalizes_current_pipeline_metrics(self) -> None:
        with self._tempdir() as root:
            summary_path = root / "summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "experiment_name": "report_test",
                        "selected_alpha": 0.5,
                        "selected_variant_name": "problem_understanding",
                        "primary_variant_name": "problem_understanding",
                        "best_condition": "injected_dynamic",
                        "best_condition_accuracy": 1.0,
                        "overall": {
                            "base": {"count": 2, "accuracy": 0.5, "avg_verification_hits": 0.0, "avg_self_correction_hits": 0.0},
                            "injected_static": {"count": 2, "accuracy": 1.0, "avg_verification_hits": 1.0, "avg_self_correction_hits": 0.5},
                        },
                        "by_task_bucket": {
                            "base": {"math": {"count": 2, "accuracy": 0.5}},
                            "injected_static": {"math": {"count": 2, "accuracy": 1.0}},
                        },
                        "by_alpha": {
                            "0.5": {
                                "overall": {
                                    "base": {"count": 2, "accuracy": 0.5},
                                    "injected_static": {"count": 2, "accuracy": 1.0},
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            merged = load_summaries([summary_path])
            self.assertEqual(merged["alpha_scores"]["0.5"], 1.0)
            self.assertIn("verification_rate", merged["overall"]["injected_static"])
            self.assertIn("math", merged["by_bucket"]["injected_static"])
            self.assertEqual(merged["meta"]["best_condition"], "injected_dynamic")

    def test_selected_vector_payload_supports_tagged_vector_artifact(self) -> None:
        indices, values, label_name = _selected_vector_payload(
            {
                "primary_label": "process_planning",
                "selected_label": "process_planning",
                "label_vectors": {
                    "process_planning": {
                        "latent_diff_top_indices": [3, 1],
                        "latent_diff_top_values": [0.7, 0.2],
                    }
                },
            }
        )
        self.assertEqual(indices, [3, 1])
        self.assertEqual(values, [0.7, 0.2])
        self.assertEqual(label_name, "process_planning")


if __name__ == "__main__":
    unittest.main()
