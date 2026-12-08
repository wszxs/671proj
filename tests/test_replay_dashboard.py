"""Data-free checks for the independent offline replay."""
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_replay_dashboard import dominant, export_session, picks, reaction, tags, usable


class ReplayDashboardTest(unittest.TestCase):
    def test_export_session_includes_only_available_group_history(self):
        nan = float("nan")
        # At t=3000 the first video has finished. The t=2000 group is still excluded by lag.
        frame = pd.DataFrame(dict(
            time_ms=[1000,2000,3000,3000], video_id=[1,2,3,4], tag=["1","2","2","1"],
            current_topic=[-1,1,2,2], direction=["unknown","explore","continue","return"],
            topic_streak=[0,1,1,1], switch_rate=[nan,nan,1.,1.], recent_feedback_n=[0,0,1,1],
            recent_long_rate=[nan,nan,1.,1.], prior_topic_feedback=["unknown","unknown","long","long"],
            topic_feedback_n=[0,0,0,1], topic_long_rate=[nan,nan,nan,1.], topic_recency_groups=[-1,-1,1,2],
            long_view=[1,0,0,1], play_time_ms=[1500,100,0,2000], eligible_multidirection=[False,False,True,True],
            GBDT_SFT=[nan,.2,.3,.8], GBDT_S=[nan,.2,.3,.7],
        )).assign(is_rand=0,group_conflict=False,duration_ms=2000,static_duration_ms=2000)
        saved = pd.DataFrame([dict(user_id=8,time_ms=3000,full_dynamic_video_id=4,full_dynamic_direction="return",
                                   full_dynamic_long_view=1,full_historical_video_id=3,full_historical_direction="continue",
                                   full_historical_long_view=0)]).set_index(["user_id","time_ms"])
        session,count = export_session((8,1000),frame,saved,{},["continue","explore","return"])
        first,second,last = session["groups"]
        self.assertEqual(count,1)
        self.assertEqual(first["reasons"],["Unknown direction"])
        fields = ["recent_feedback_n","recent_long_rate","prior_topic_feedback","switch_rate","usable_groups"]
        for group in (first,second):
            self.assertEqual([group[k] for k in fields],[0,None,"unknown",None,0])
        self.assertEqual([last[k] for k in fields],[1,1.,"long",1.,1])
        self.assertEqual((last["usable"],last["current"],last["dominant"],last["streak"]),([0],2,1,1))
        self.assertEqual(last["picks"],{"dynamic":4,"historical":3})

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
