"""Register the PPO task for flat ground and pyramid stairs."""

import gymnasium as gym


gym.register(
    id="Imgo2-stair-course-ppo",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:Imgo2StairCourseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:Imgo2StairCoursePPORunnerCfg",
    },
)
