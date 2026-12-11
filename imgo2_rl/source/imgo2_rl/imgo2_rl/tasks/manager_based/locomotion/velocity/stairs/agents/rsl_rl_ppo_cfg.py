from isaaclab.utils import configclass

from ...base_move.agents.rsl_rl_ppo_cfg import Imgo2RoughPPORunnerCfg


@configclass
class Imgo2StairCoursePPORunnerCfg(Imgo2RoughPPORunnerCfg):
    # Share the Rough PPO output directory. Each run still has its own timestamp.
    max_iterations = 12000
