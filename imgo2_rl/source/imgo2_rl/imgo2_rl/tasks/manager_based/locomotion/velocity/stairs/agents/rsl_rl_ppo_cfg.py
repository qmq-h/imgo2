from isaaclab.utils import configclass

from ...base_move.agents.rsl_rl_ppo_cfg import Imgo2RoughPPORunnerCfg


@configclass
class Imgo2StairCoursePPORunnerCfg(Imgo2RoughPPORunnerCfg):
    experiment_name = "base_move_stair_course_pyramid"
    max_iterations = 1500
