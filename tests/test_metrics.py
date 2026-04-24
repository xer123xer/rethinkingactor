from __future__ import annotations

import unittest
from unittest.mock import patch

from rethinking.metrics import (
    answers_match,
    ends_with_boxed_answer,
    extract_final_answer,
    extract_final_answer_supervised,
    final_boxed_answer_span,
    normalize_generated_text,
    reasoning_behavior_spans,
    response_features,
    response_step_spans,
    strip_tag_markup,
    tagged_span_map,
)


class MetricsTest(unittest.TestCase):
    def test_extract_final_answer_prefers_marker(self) -> None:
        text = "Step 1: compute.\nCheck: verify.\nFinal Answer: 12"
        self.assertEqual(extract_final_answer(text), "12")

    def test_extract_final_answer_handles_answer_tag_with_units(self) -> None:
        text = "Final Answer: <answer>3,360 points</answer>"
        self.assertEqual(extract_final_answer(text), "3360")

    def test_extract_final_answer_handles_multiline_marker_and_boxed(self) -> None:
        text = "Work shown.\n\nFinal Answer:\n\\boxed{10}"
        self.assertEqual(extract_final_answer(text), "10")

    def test_extract_final_answer_handles_finalanswer_without_space(self) -> None:
        text = "Reasoning...\nFinalAnswer: $520.00"
        self.assertEqual(extract_final_answer(text), "520.00")

    def test_answers_match_handles_numeric_equivalence(self) -> None:
        self.assertTrue(answers_match("Final Answer: 3/2", "1.5"))
        self.assertFalse(answers_match("Final Answer: 2", "3"))

    def test_answers_match_handles_wrapped_numeric_answer(self) -> None:
        self.assertTrue(answers_match("** <answer>$1,100</answer>", "1100"))
        self.assertTrue(answers_match("** <answer>34 hours</answer>", "34"))

    def test_extract_final_answer_handles_multiple_choice_marker(self) -> None:
        text = "Reasoning...\nFinal Answer: C"
        metadata = {
            "question_format": "multiple_choice",
            "choices": [
                {"label": "A", "text": "alpha"},
                {"label": "B", "text": "beta"},
                {"label": "C", "text": "gamma"},
                {"label": "D", "text": "delta"},
            ],
        }
        self.assertEqual(extract_final_answer(text, gold_answer="C", metadata=metadata), "C")

    def test_answers_match_handles_multiple_choice_option_text(self) -> None:
        metadata = {
            "question_format": "multiple_choice",
            "choices": [
                {"label": "A", "text": "alpha"},
                {"label": "B", "text": "beta"},
                {"label": "C", "text": "gamma"},
                {"label": "D", "text": "delta"},
            ],
        }
        self.assertTrue(answers_match("Final Answer: gamma", "C", metadata=metadata))
        self.assertFalse(answers_match("Final Answer: beta", "C", metadata=metadata))

    def test_response_features_detects_cot_signals(self) -> None:
        text = (
            "Step 1: compute the base quantity.\n"
            "Step 2: 2 + 3 = 5.\n"
            "Check: verify the result.\n"
            "Final Answer: 10"
        )
        features = response_features(text)
        self.assertTrue(features["cot_presence"])
        self.assertGreaterEqual(features["step_count"], 2)
        self.assertGreaterEqual(features["verification_hits"], 1)
        self.assertTrue(features["has_intermediate_equations"])
        self.assertGreaterEqual(features["reasoning_trace_score"], 3)
        self.assertTrue(features["has_keyword_signal"])
        self.assertGreaterEqual(features["keyword_signal_hits"], 1)

    def test_reasoning_behavior_spans_extracts_local_windows(self) -> None:
        text = (
            "Step 1: 2 + 3 = 5.\n"
            "Wait: let me check the result before finalizing it.\n"
            "Final Answer: 5"
        )
        spans = reasoning_behavior_spans(text)
        self.assertIn("deduction", spans)
        self.assertIn("reflection", spans)
        self.assertIn("nonreflection", spans)
        self.assertGreaterEqual(spans["deduction"][0]["end"], spans["deduction"][0]["start"])

    def test_reasoning_behavior_spans_extracts_tagged_reflection(self) -> None:
        text = (
            "Step 1: Set up the arithmetic.\n"
            "<reflection>\n"
            "Wait, let me check the subtraction.\n"
            "</reflection>\n"
            "Step 2: Finish the computation.\n"
            "Final Answer: 4"
        )
        spans = reasoning_behavior_spans(text)
        self.assertIn("reflection", spans)
        self.assertIn("nonreflection", spans)
        self.assertTrue(any("let me check" in span["text"].lower() for span in spans["reflection"]))

    def test_response_step_spans_assigns_indices(self) -> None:
        text = "Step 1: Compute 2 + 3 = 5.\nWait, that seems wrong.\nFinal Answer: 5"
        steps = response_step_spans(text)
        self.assertEqual([step["index"] for step in steps], [0, 1, 2])

    def test_reasoning_behavior_spans_marks_backtracking(self) -> None:
        text = "Step 1: 2 + 2 = 5.\nWait, that seems wrong, so recompute it.\nFinal Answer: 4"
        spans = reasoning_behavior_spans(text)
        self.assertIn("backtracking", spans)
        self.assertTrue(any("recompute" in span["text"].lower() for span in spans["backtracking"]))

    def test_response_features_counts_reflection_keywords(self) -> None:
        text = (
            "Step 1: 2 + 2 = 5.\n"
            "Wait, let me check that.\n"
            "That seems wrong, so recompute it.\n"
            "Final Answer: 4"
        )
        features = response_features(text)
        self.assertGreaterEqual(features["reflection_keyword_hits"], 1)
        self.assertGreaterEqual(features["backtracking_keyword_hits"], 1)
        self.assertGreaterEqual(features["keyword_signal_hits"], 2)

    def test_normalize_generated_text_restores_spaces_and_newlines(self) -> None:
        text = "ĊStepĠ1:Ġ2Ġ+Ġ3Ġ=Ġ5.ĊĊWait,ĠletĠmeĠcheck.ĊĊFinalĠAnswer:Ġ5"
        normalized = normalize_generated_text(text)
        self.assertIn("Step 1: 2 + 3 = 5.", normalized)
        self.assertIn("Wait, let me check.", normalized)
        self.assertIn("Final Answer: 5", normalized)
        steps = response_step_spans(text)
        self.assertEqual([step["index"] for step in steps], [0, 1, 2])

    @patch("rethinking.metrics._deepseek_extract_answer", return_value="520")
    def test_extract_final_answer_supervised_uses_deepseek_for_ambiguous_sentence(self, mocked_extract) -> None:
        text = "Final Answer: Red Car: $60, Blue Car: $100"
        self.assertEqual(extract_final_answer_supervised(text, api_key="dummy"), "520")
        mocked_extract.assert_called_once()

    def test_tagged_span_map_extracts_multiple_labels(self) -> None:
        text = (
            "<problem_understanding>Read the question statement carefully.</problem_understanding>\n"
            "<process_planning>Let x be the unknown and plan the steps.</process_planning>\n"
            "\\boxed{12}"
        )
        spans = tagged_span_map(text, ["problem_understanding", "process_planning"])
        self.assertEqual(len(spans["problem_understanding"]), 1)
        self.assertEqual(len(spans["process_planning"]), 1)
        self.assertIn("statement", spans["problem_understanding"][0]["text"])

    def test_strip_tag_markup_preserves_reasoning_text(self) -> None:
        text = "<hypothetical_reasoning>Suppose n is even.</hypothetical_reasoning>\n\\boxed{4}"
        stripped = strip_tag_markup(text)
        self.assertIn("Suppose n is even.", stripped)
        self.assertNotIn("<hypothetical_reasoning>", stripped)

    def test_boxed_answer_helpers_require_final_boxed_suffix(self) -> None:
        text = "Reasoning line.\n\\boxed{7}"
        self.assertTrue(ends_with_boxed_answer(text))
        span = final_boxed_answer_span(text)
        self.assertIsNotNone(span)
        assert span is not None
        self.assertEqual(text[span[0]:span[1]], "\\boxed{7}")

    def test_response_features_treats_boxed_suffix_as_final_answer(self) -> None:
        text = "Step 1: compute it carefully.\n\\boxed{9}"
        features = response_features(text)
        self.assertTrue(features["has_final_answer"])


if __name__ == "__main__":
    unittest.main()
