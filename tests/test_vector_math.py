from __future__ import annotations

import unittest

from rethinking.vector_math import topk_positive


class VectorMathTest(unittest.TestCase):
    def test_topk_positive_filters_non_positive_values_and_sorts_descending(self) -> None:
        indices, values = topk_positive([0.4, -0.9, 0.6, 0.0, 0.6], 3)
        self.assertEqual(indices, [2, 4, 0])
        self.assertEqual(values, [0.6, 0.6, 0.4])

    def test_topk_positive_returns_fewer_items_when_not_enough_positive_values(self) -> None:
        indices, values = topk_positive([-0.2, 0.0, 0.3], 5)
        self.assertEqual(indices, [2])
        self.assertEqual(values, [0.3])


if __name__ == "__main__":
    unittest.main()
