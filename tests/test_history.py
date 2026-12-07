"""Checks for simultaneity, topic ties and feedback leakage in feature construction."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_features import generate


class HistoryTest(unittest.TestCase):
    def test_group_features_use_only_the_past(self):
        tags = [frozenset({2}), frozenset({5, 7}), frozenset({5}), frozenset({9})]
        events = pd.DataFrame({
            "time_ms": [1, 2, 2, 3, 3, 3], "code": [0, 1, 2, 0, 2, 3],
            "long_view": [1, 0, 1, 1, 0, 0], "play_time_ms": [20000, 500, 20000, 20000, 0, 1000],
        }).assign(user_id=1, tab=2, sid=1, duration_ms=35000, is_rand=0, conflict=False)
        result = generate(events, tags)
        self.assertEqual(result.direction.tolist(), [0, 3, 3, 2, 1, 3])
        self.assertEqual(result.topic_feedback_n.tolist(), [0, 0, 0, 1, 2, 0])
        self.assertEqual(result.prior_topic_feedback.tolist(), [0, 1, 1, 1, 1, 1])
        self.assertTrue(result.eligible_multidirection.iloc[-3:].all())
        swapped = events.iloc[[0, 2, 1, 3, 4, 5]].reset_index(drop=True)
        swapped.loc[3:, ["long_view", "play_time_ms"]] = 0
        pd.testing.assert_frame_equal(result.iloc[3:], generate(swapped, tags).iloc[3:])

    def test_tie_uses_minimum_tag_and_unknown_resets_at_boundary(self):
        events = pd.DataFrame({"time_ms": [1, 2, 3, 4], "code": [0, 1, 1, 1],
                               "sid": [1, 1, -1, 2]}).assign(
            user_id=1, tab=2, duration_ms=35000, is_rand=0, conflict=False,
            long_view=0, play_time_ms=1000)
        result = generate(events, [frozenset({1, 5}), frozenset({1})])
        self.assertEqual(result.current_topic.tolist(), [-1, 1, -1, -1])
        self.assertEqual(result.direction.tolist(), [0, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
