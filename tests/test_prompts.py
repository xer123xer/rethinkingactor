from __future__ import annotations

import unittest

from rethinking.model_backends import step_boundary_signal
from rethinking.prompts import build_messages


class PromptTest(unittest.TestCase):
    def test_tagged_reasoning_prompt_starts_with_step_by_step_instruction(self) -> None:
        messages = build_messages(
            "What is 2 + 2?",
            "tagged_reasoning",
            tag_labels=["problem_understanding", "process_planning"],
        )
        user_prompt = messages[1]["content"]
        self.assertTrue(user_prompt.startswith("Show the answer step by step."))
        self.assertIn("\\boxed{answer}", user_prompt)

    def test_direct_prompt_requires_boxed_answer_without_explicit_cot_request(self) -> None:
        messages = build_messages("What is 2 + 2?", "direct")
        user_prompt = messages[1]["content"]
        self.assertIn("\\boxed{answer}", user_prompt)
        self.assertNotIn("Show the answer step by step.", user_prompt)
        self.assertIn("blank line", user_prompt)

    def test_step_boundary_signal_detects_double_newline(self) -> None:
        self.assertEqual(
            step_boundary_signal("Step 1: Compute carefully.\n\n"),
            ("double_newline", ""),
        )

    def test_step_boundary_signal_detects_completed_marker_line(self) -> None:
        self.assertEqual(
            step_boundary_signal("Check: verify the arithmetic.\n"),
            ("line_marker", "Check: verify the arithmetic."),
        )


if __name__ == "__main__":
    unittest.main()
