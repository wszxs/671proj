import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from build_features import generate, DIRECTIONS, FEEDBACK
from final_diagnostics import verify_selector
from replay_protocols import replay, ID


class PolicyProtocolTest(unittest.TestCase):
    def test_ties_direction_fallback_and_zero_hit_groups(self):
        verify_selector()

    def test_recent_unfinished_feedback_and_gap(self):
        epoch = pd.Timestamp("2022-04-09 00:00",tz="Asia/Shanghai").value//1_000_000
        clock = epoch+np.array([0,2000,4000,6000,16000,1000000])
        t = clock[[0,0,1,2,3,4,5]]
        raw = pd.DataFrame(dict(time_ms=t,video_id=np.arange(len(t)),code=[0,1,1,0,0,1,1],
                 long_view=[0,0,0,0,0,0,0],play_time_ms=[4000,1000,100,100,100,100,100]))
        raw = raw.assign(user_id=1,tab=1,sid=1,duration_ms=20000,is_rand=0,conflict=False)
        original = generate(raw,[frozenset({3}),frozenset({4})])
        original["direction"] = original.direction.map(dict(enumerate(DIRECTIONS)))
        original["prior_topic_feedback"] = original.prior_topic_feedback.map(dict(enumerate(FEEDBACK)))
        e = pd.concat([raw,original],axis=1).assign(date=20220409,tag=raw.code.map({0:"3",1:"4"}),
               static_duration_ms=20000,age_days=1,video_type="normal",exposure_hour=0)
        idx = pd.MultiIndex.from_arrays([[1]*6,clock],names=ID)
        boundaries = pd.DataFrame({"15":[epoch]*5+[clock[-1]],"30":epoch,"60":epoch},index=idx)
        runs = dict(replay(e,boundaries))
        a = runs["primary"]
        # First group still playing at 4 s despite the intervening group; becomes usable at 6 s.
        self.assertEqual(a.loc[a.time_ms==clock[2],"recent_feedback_n"].item(),0)
        self.assertEqual(a.loc[a.time_ms==clock[3],"recent_feedback_n"].item(),3)
        self.assertEqual(runs["gap15"].iloc[-1].direction,"unknown")
        self.assertNotEqual(a.iloc[-1].direction,"unknown")
        self.assertEqual(runs["window3"].iloc[-1].recent_feedback_n,2)


if __name__=="__main__":
    unittest.main()
