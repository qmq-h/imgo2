"""Advance each route after success and report separate ascent and descent rates."""

import torch

from ..geometry import ASCENT_ONLY, START_ON_TOP
from .state import task_state


def course_levels(env, env_ids):
    state = task_state(env)
    terrain = env.scene.terrain
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    geometry = state.geometry[ids]
    stairs = geometry[:, 0].bool() & state.initialized[ids]
    selected = ids[stairs]
    if env.common_step_counter == 0 or len(selected) == 0:
        return {"level": terrain.terrain_levels.float().mean(), "success_rate": 0.}

    valid_success = state.success[ids] & ~env.termination_manager.terminated[ids]
    successes = valid_success[stairs]
    if env.cfg.stairs_enable_curriculum:
        level = terrain.terrain_levels[selected]
        level = (level + torch.where(successes, 1, -1)).clamp(0, terrain.max_terrain_level - 1)
        terrain.terrain_levels[selected] = level
        terrain.env_origins[selected] = terrain.terrain_origins[level, terrain.terrain_types[selected]]

    stats = {
        "level": terrain.terrain_levels[selected].float().mean(),
        "success_rate": successes.float().mean(),
        "completed_episodes": float(len(selected)),
    }
    from_top = stairs & geometry[:, START_ON_TOP].bool()
    ascent_only = stairs & geometry[:, ASCENT_ONLY].bool()
    continuous = stairs & ~from_top & ~ascent_only
    if continuous.any():
        stats["platform_reached_rate"] = state.platform_reached[ids][continuous].float().mean()
        stats["course_success_rate"] = valid_success[continuous].float().mean()
    attempts_descent = stairs & ~ascent_only
    if attempts_descent.any():
        stats["left_platform_rate"] = state.left_platform[ids][attempts_descent].float().mean()
    if from_top.any():
        stats["descent_success_rate"] = valid_success[from_top].float().mean()
    if ascent_only.any():
        stats["ascent_success_rate"] = valid_success[ascent_only].float().mean()
    return stats
