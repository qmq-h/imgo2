"""PPO environment for flat walking and convex/recessed pyramid stairs."""

from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .. import mdp as walking
from ..base_move.rough_env_cfg import Imgo2RoughEnvCfg
from . import mdp
from .mdp import rewards
from .terrain import StairTerrainGeneratorCfg, StairTerrainImporter


REWARD_WEIGHTS = {
    "flat_orientation_l2": -5.0,
    "base_height_l2": -35.0,
    "joint_torques_l2": -2.5e-6,
    "joint_acc_l2": -5.0e-9,
    "joint_deviation_l1": -0.5,
    "joint_power": -2.0e-5,
    "stand_still": -0.2,
    "action_rate_l2": -0.01,
    "undesired_contacts": -0.5,
    "contact_forces": -0.025,
    "track_lin_vel_xy_exp": 1.5,
    "track_ang_vel_z_exp": 1.2,
    "feet_air_time": 1.2,
    "feet_slide": -0.15,
    "feet_height_body": -4.0,
}

# (Effective weight on flat tiles, effective weight on stair tiles.)
FLAT_WALK_WEIGHTS = {
    "lin_vel_z_l2": (-4.0, -0.8),
    "ang_vel_xy_l2": (-1.0, -1.0),
    "joint_mirror": (-0.4, -0.08),
    "feet_air_time_variance": (-4.0, -0.8),
}


@configclass
class Imgo2StairCourseEnvCfg(Imgo2RoughEnvCfg):
    stairs_enable_curriculum: bool = True
    stairs_success_hold_s: float = .3
    stair_course_keep_high_stairs: bool = False
    stair_reverse_descent_probability: float = .5

    stair_turn_probability: float = .30  # 仅独立上楼列抽样
    stair_curriculum_batch: int = 20

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = StairTerrainGeneratorCfg()
        self.scene.terrain.class_type = StairTerrainImporter
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.num_envs = 4096
        self.episode_length_s = 70.
        # Override policy.history_length for a history PPO run using the same task.
        self.observations.policy.history_length = 0
        self.observations.policy.flatten_history_dim = True
        self.events.randomize_reset_base.func = mdp.reset_course_root
        self.events.randomize_reset_base.params = {"asset_cfg": SceneEntityCfg("robot")}
        self.commands.base_velocity = mdp.StairVelocityCommandCfg(
            asset_name="robot", resampling_time_range=(8., 8.),
            rel_standing_envs=.10, heading_command=False, debug_vis=False,
            ranges=mdp.StairVelocityCommandCfg.Ranges(
                lin_vel_x=(-.8, .8), lin_vel_y=(-.4, .4), ang_vel_z=(-1., 1.), heading=None,
            ),
        )

        for name, weight in REWARD_WEIGHTS.items():
            getattr(self.rewards, name).weight = weight
        for name, (flat_weight, stair_weight) in FLAT_WALK_WEIGHTS.items():
            term = getattr(self.rewards, name)
            term.func = getattr(rewards, name)
            term.weight = flat_weight
            term.params["stair_scale"] = stair_weight / flat_weight
        self.rewards.diagonal_footfall.func = rewards.StairDiagonalFootfallReward
        self.rewards.diagonal_footfall.weight = 0.05
        self.rewards.diagonal_footfall.params["stair_scale"] = 0.2
        self.rewards.joint_pos_penalty = None
        self.rewards.feet_height_body.func = rewards.feet_height_body
        self.rewards.base_height_l2.func = rewards.base_height_l2
        self.rewards.base_height_l2.params["target_height"] = 0.33
        self.rewards.flat_orientation_l2.func = rewards.flat_only_orientation
        self.rewards.feet_air_time.func = rewards.approach_and_flat_air_time
        self.rewards.stair_progress = RewardTermCfg(
            func=rewards.stair_progress, weight=.35, params={"command_name": "base_velocity"},
        )
        self.rewards.stair_platform_success = RewardTermCfg(func=rewards.platform_success, weight=5.)
        self.rewards.stair_turn_success = RewardTermCfg(func=rewards.turn_success, weight=5.)
        self.rewards.stair_bottom_success = RewardTermCfg(func=rewards.bottom_success, weight=5.)
        self.rewards.stair_swing_time = RewardTermCfg(
            func=rewards.stair_swing_time, weight=.8, params={"command_name": "base_velocity"},
        )
        self.rewards.stair_foot_clearance = RewardTermCfg(
            func=rewards.stair_foot_clearance,
            weight=.9,
            params={
                "command_name": "base_velocity",
                "foot_spheres": rewards.read_foot_spheres(self.scene.robot.spawn.asset_path),
            },
        )
        self.rewards.stair_high_platform_success = RewardTermCfg(
            func=rewards.high_platform_success, weight=2.,
        )
        self.rewards.stair_ascent_foot_placement = RewardTermCfg(
            func=rewards.AscentFootPlacementReward,
            weight=1.0,
            params={"command_name": "base_velocity"},
        )
        self.rewards.stair_descent_foot_placement = RewardTermCfg(
            func=rewards.DescentFootPlacementReward,
            weight=.4,
            params={"command_name": "base_velocity", "min_step_height": .08},
        )
        self.terminations.illegal_contact = TerminationTermCfg(
            func=walking.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.},
        )
        self.terminations.time_out.func = mdp.moving_time_out
        self.terminations.terrain_out_of_bounds = None
        self.terminations.stair_route_failure = TerminationTermCfg(func=mdp.stair_route_failure)
        self.terminations.turn_complete = TerminationTermCfg(func=mdp.turn_complete, time_out=True)
        self.terminations.fallen = TerminationTermCfg(func=mdp.fallen)
        self.terminations.tile_exit = TerminationTermCfg(func=mdp.tile_exit, time_out=True)
        self.terminations.ascent_only_complete = TerminationTermCfg(func=mdp.ascent_only_complete, time_out=True)
        self.curriculum.terrain_levels = CurriculumTermCfg(func=mdp.course_levels)
        self.disable_zero_weight_rewards(keep=("diagonal_footfall",))
