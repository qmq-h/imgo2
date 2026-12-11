"""Contracts for separating observation latency from actuator and policy timing."""
import unittest
import numpy as np
import pandas as pd

from diagnose_roll_factors import make_schedule, Harness, CASES


class TimingContract(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(input_captured_ms=[1000,1021,1040,1062],t_mono_ms=[1006,1027,1048,1068]))

    def test_uniform_has_no_implicit_twenty_ms_extra_delay(self):
        c,a=make_schedule(self.frame(),1.,1.08,.0005)
        np.testing.assert_array_equal(c,[0,40,80,120])
        np.testing.assert_array_equal(c,a)

    def test_capture_jitter_does_not_add_pipeline_latency(self):
        c,a=make_schedule(self.frame(),1.,1.08,.0005,"logged_capture")
        np.testing.assert_array_equal(c,[0,42,80,124]);np.testing.assert_array_equal(c,a)

    def test_pipeline_replays_end_to_end_once(self):
        c,a=make_schedule(self.frame(),1.,1.08,.0005,"logged_pipeline")
        np.testing.assert_array_equal(a-c,[12,12,16,12])

    def test_known_fixed_latency_is_separate_from_sensor_age(self):
        c,a=make_schedule(self.frame(),1.,1.08,.0005,"fixed_pipeline",5.5)
        np.testing.assert_array_equal(a-c,11)

    def test_network_is_not_reused_at_untrained_pd_gains(self):
        for case in CASES.values():
            self.assertFalse("gain" in case and case.get("actuator")=="network")


if __name__=="__main__":unittest.main()
