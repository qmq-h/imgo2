"""Bounded stair scene smoke check; optionally drive it with an officially exported JIT.

Use the normal run_isaaclab.sh launcher. This script never exports a policy or
starts a training job. A zero-action preview validates neither gait nor climbing.
"""

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Imgo2-stair-course-ppo")
parser.add_argument("--num_envs", type=int, default=15)
parser.add_argument("--steps", type=int, default=250)
parser.add_argument("--level", type=int, help="Fix any training level (0..9), without curriculum.")
parser.add_argument("--history-length", type=int, default=1, help="Number of actor observation frames, including the current frame.")
parser.add_argument("--policy", type=Path, help="Exported policy.pt with the matching actor history length.")
parser.add_argument("--config-only", action="store_true", help="Resolve registry/config without constructing PhysX.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if min(args.steps, args.num_envs, args.history_length) < 1:
    parser.error("steps, num_envs and history-length must be positive")
app = AppLauncher(args)

import gymnasium as gym
import torch

import imgo2_rl.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.geometry import (
    DEFAULT_STEP_COUNTS, DEFAULT_STEP_HEIGHTS, flat_columns, validate_layout,
)


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.history_length > 1:
        cfg.observations.policy.history_length = args.history_length
    if args.level is not None:
        if not 0 <= args.level < len(DEFAULT_STEP_COUNTS):
            raise ValueError("level must be 0..9")
        terrain = cfg.scene.terrain.terrain_generator
        terrain.num_rows = 1
        terrain.step_counts = (DEFAULT_STEP_COUNTS[args.level],)
        terrain.step_heights = (DEFAULT_STEP_HEIGHTS[args.level],)
        cfg.scene.terrain.max_init_terrain_level = 0
        cfg.stairs_enable_curriculum = False
        cfg.stair_course_keep_high_stairs = False
    terrain = cfg.scene.terrain.terrain_generator
    validate_layout(terrain)
    cfg.viewer.origin_type = "env"
    course_column = flat_columns(terrain) + terrain.ascent_only_columns
    cfg.viewer.env_index = min(args.num_envs - 1, math.ceil(course_column * args.num_envs / terrain.num_cols))
    cfg.viewer.eye = (8., -10., 6.)
    cfg.viewer.lookat = (7., 0., 1.)
    cfg.validate()
    print(f"[stairs] task={args.task} levels={cfg.scene.terrain.terrain_generator.step_counts}")
    print(f"[stairs] heights={cfg.scene.terrain.terrain_generator.step_heights}, episode={cfg.episode_length_s}s")
    if args.config_only:
        print("[stairs] CONFIG_CHECK_PASSED")
        return
    cfg.commands.base_velocity.debug_vis = False
    env = gym.make(args.task, cfg=cfg)
    try:
        observations, _ = env.reset()
        assert observations["policy"].shape == (args.num_envs, 45 * args.history_length), (
            "Actor observation shape must match the selected history length"
        )
        assert observations["critic"].shape == (args.num_envs, 235), "Critic observation contract changed"
        policy = torch.jit.load(str(args.policy.resolve()), map_location=env.unwrapped.device) if args.policy else None
        if policy is not None:
            policy.eval()
        executed_steps = 0
        for step in range(args.steps):
            if not app.app.is_running():
                break
            with torch.inference_mode():
                actions = policy(observations["policy"]) if policy else torch.zeros(
                    (env.unwrapped.num_envs, 12), device=env.unwrapped.device,
                )
                observations, rewards, terminated, truncated, _ = env.step(actions.clamp(-3, 3))
                executed_steps += 1
                if not torch.isfinite(observations["policy"]).all() or not torch.isfinite(rewards).all():
                    raise RuntimeError("Non-finite actor observations or rewards")
        print(f"[stairs] completed {executed_steps} steps; actor={tuple(observations['policy'].shape)}")
        print(f"[stairs] critic={tuple(observations['critic'].shape)}, actor_history={args.history_length}")
        print("[stairs] bounded runtime smoke only; no climbing success claim")
    finally:
        env.close()


try:
    main()
finally:
    app.app.close()
