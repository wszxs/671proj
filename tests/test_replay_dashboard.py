"""Data-free checks for the independent offline replay."""
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_replay_dashboard import dominant, picks, reaction, tags, usable


class ReplayDashboardTest(unittest.TestCase):
    def test_distinct_votes_and_smallest_tag_tie(self):
        group = pd.DataFrame({"tag": ["7, 7,7,-1, ,4", "9", "-8", None]})
        rows = [{"tags": tags(value)} for value in group.tag]
        self.assertEqual(dominant(rows), 4)
        self.assertEqual(dominant(rows[2:]), -1)

    def test_usable_only_after_playback_and_one_intervening_group(self):
        group = pd.DataFrame({"time_ms": [1000,1000], "long_view": [0,1], "play_time_ms": [300,900]})
        rows = group.to_dict("records")
        self.assertFalse(usable(rows, 2100, 2))  # The longest single play fits; their sum does not.
        self.assertTrue(usable(rows, 2200, 2))
        self.assertFalse(usable(rows, 9999, 1))
        self.assertTrue(usable(rows, 9999, 5))
        self.assertFalse(usable(rows, 9999, 6))
        for field in ["long_view","play_time_ms"]:
            with self.subTest(field=field):
                self.assertFalse(usable(group.assign(**{field:[-1,0]}).to_dict("records"), 9999, 3))

    def test_reaction_only_on_dominant_topic_rows(self):
        group = pd.DataFrame({"tags":[{2},{9}], "long_view":[0,1], "duration_ms":[2000,9000],
                              "play_time_ms":[1999,8000]})
        self.assertEqual(reaction(group.to_dict("records"),2),"brief")
        group.loc[0,"play_time_ms"] = 2000
        self.assertEqual(reaction(group.to_dict("records"),2),"other")
        self.assertEqual(reaction(group.to_dict("records"),1),"unknown")

    def test_policy_ties_and_missing_priority_direction(self):
        group = pd.DataFrame({"video_id":[7,5,8,3], "direction":["explore","explore","return","return"],
                              "GBDT_SFT":[.4,.4,.9,.9]})
        rank = ["continue","explore","return"]
        model,rule = picks(group.to_dict("records"),rank)
        self.assertEqual((model["video_id"],rule["video_id"]),(3,5))
        group.loc[3,"direction"] = "continue"
        model,rule = picks(group.iloc[::-1].to_dict("records"),rank)
        self.assertEqual((model["video_id"],rule["video_id"]),(3,3))
