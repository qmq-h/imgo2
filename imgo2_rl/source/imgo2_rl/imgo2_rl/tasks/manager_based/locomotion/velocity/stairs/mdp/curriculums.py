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
    turn = stairs & state.turn_episode[ids]
    stairs &= ~state.turn_episode[ids]
    selected = ids[stairs]
    if env.common_step_counter == 0 or not (stairs | turn).any():
        return {"level": terrain.terrain_levels.float().mean(), "success_rate": 0.}

    valid_success = state.success[ids] & ~env.termination_manager.terminated[ids]
    successes = valid_success[stairs]
    if env.cfg.stairs_enable_curriculum and len(selected):
        level = terrain.terrain_levels[selected]
        role = (geometry[stairs, ASCENT_ONLY].long() + 2 * geometry[stairs, START_ON_TOP].long()
                + state.reverse_descent[selected].long())
        group = level * 4 + role
        state.course_attempts.scatter_add_(0, group, torch.ones_like(group))
        state.course_wins.scatter_add_(0, group, successes.long())
        ready = state.course_attempts >= env.cfg.stair_curriculum_batch
        rate = state.course_wins / state.course_attempts.clamp_min(1)
        decision = (rate >= .8).long() - (rate <= .3).long()
        state.course_decision[ready] = decision[ready]
        level = (level + state.course_decision[group]).clamp(0, terrain.max_terrain_level - 1)
        state.course_attempts[ready] = 0
        state.course_wins[ready] = 0
        terrain.terrain_levels[selected] = level
        terrain.env_origins[selected] = terrain.terrain_origins[level, terrain.terrain_types[selected]]

    stats = {
        "level": terrain.terrain_levels[ids[stairs | turn]].float().mean(),
        "success_rate": successes.float().sum() / max(1, len(selected)),
        "completed_episodes": float(len(selected)),
    }
    if turn.any():
        stats["turn_success_rate"] = (state.turn_done[ids][turn] & ~env.termination_manager.terminated[ids][turn]).float().mean()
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
