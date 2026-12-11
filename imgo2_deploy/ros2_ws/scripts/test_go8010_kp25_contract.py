"""Synthetic command/feedback causality and discontinuity contract checks."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from train_go8010_kp25 import load_samples


class DataContract(unittest.TestCase):
    def make_data(self):
        n=40
        data=dict(t_mono_ms=1000+np.arange(n)*5,tick=np.arange(n),gen=np.zeros(n),
                  mode=np.full(n,3),valid_mask=np.full(n,4095),err_mask=np.zeros(n),clamped=np.zeros(n))
        for axis in range(12):
            for key,value in dict(kp=25,kd=.8,dq_des=0,tau_ff=0,age=2,q=0,dq=1,tau=3).items():
                data[f"{key}_{axis:02}"]=np.full(n,value)
            data[f"q_des_{axis:02}"]=10+np.arange(n,dtype=float)
        return pd.DataFrame(data)

    def sample(self,df):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"robot.csv";df.to_csv(p,index=False)
            return load_samples(p)[0]

    def test_previous_command_and_exact_five_ms_history(self):
        samples=self.sample(self.make_data())
        for x,y,idx in samples.values():
            end=idx["row"]; expected=10+end[:,None]-np.array([1,2,3])
            np.testing.assert_array_equal(x[:,:3].numpy(),expected)
            np.testing.assert_array_equal(x[:,3:].numpy(),1)
            np.testing.assert_array_equal(y.numpy(),3)

    def test_one_wrong_axis_gain_invalidates_every_group_and_history(self):
        d=self.make_data();d.loc[10,"kp_11"]=23
        for x,y,idx in self.sample(d).values():
            self.assertFalse(np.isin(idx["row"],[10,11,12,13]).any())
            self.assertTrue((idx["row"]==14).any())

    def test_no_history_across_generation_or_tick_gap(self):
        d=self.make_data();d.loc[20:,"gen"]=1;d.loc[30:,"tick"]+=1
        for x,y,idx in self.sample(d).values():
            self.assertFalse(np.isin(idx["row"],[20,21,22,30,31,32]).any())
            self.assertTrue((idx["row"]==23).any())
            self.assertTrue((idx["row"]==33).any())

    def test_nonmonotonic_host_time_rejected(self):
        d=self.make_data();d.loc[10,"t_mono_ms"]=d.loc[9,"t_mono_ms"]
        with self.assertRaises(AssertionError):self.sample(d)


if __name__=="__main__":
    unittest.main()
