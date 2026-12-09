"""Spawn on the lower approach or the high rim, according to the route."""

import torch

from isaaclab.utils.math import quat_from_euler_xyz

from ..geometry import ASCENT_ONLY, PLATFORM_END, START_ON_TOP
from .state import task_state


def _assign_fixed_high_stairs(env, env_ids, geometry):
    """Reserve half the dedicated ascent and descent environments for high stairs."""
    terrain = env.scene.terrain
    even_ids = env_ids.remainder(2) == 0
    fixed_ascent = geometry[:, ASCENT_ONLY].bool() & even_ids
    fixed_descent = geometry[:, START_ON_TOP].bool() & even_ids
    selected = fixed_ascent | fixed_descent
    ids = env_ids[selected]
    highest = terrain.max_terrain_level - 1
    descent_rows = (highest - (ids // 2).remainder(2)).clamp_min(0)
    rows = torch.where(fixed_ascent[selected], highest, descent_rows)
    terrain.terrain_levels[ids] = rows
    terrain.env_origins[ids] = terrain.terrain_origins[rows, terrain.terrain_types[ids]]


def reset_course_root(env, env_ids, asset_cfg):
    robot = env.scene[asset_cfg.name]
    state = task_state(env)
    geometry = state.geometry[env_ids]
    if env.cfg.stair_course_keep_high_stairs:
        _assign_fixed_high_stairs(env, env_ids, geometry)
        geometry = state.geometry[env_ids]
    stairs = geometry[:, 0].bool()
    from_top = geometry[:, START_ON_TOP].bool()
    root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] += env.scene.env_origins[env_ids]
    # The mesh origin is shared by the routes. The high-rim spawn adds an offset.
    root[:, 0] += torch.where(from_top, (geometry[:, 5] + geometry[:, PLATFORM_END]) / 2., 0.)
    root[:, 2] += torch.where(from_top, geometry[:, 6], 0.)
    noise = torch.rand((len(env_ids), 3), device=env.device) * 2 - 1
    root[:, 0] += noise[:, 0] * .15
    root[:, 1] += noise[:, 1] * torch.where(stairs, .12, .5)
    yaw = noise[:, 2] * torch.where(stairs, .12, torch.pi)
    reverse = from_top & (torch.rand(len(env_ids), device=env.device) < env.cfg.stair_reverse_descent_probability)
    state.reverse_descent[env_ids] = reverse
    def sample_uniform():
        return torch.rand(len(env_ids), device=env.device)

    state.turn_episode[env_ids] = geometry[:, ASCENT_ONLY].bool() & (sample_uniform() < env.cfg.stair_turn_probability)
    # 选取凸形上行踏面中点，最末平台不作为原地转圈地点。
    tread = torch.floor(sample_uniform() * (geometry[:, 1] - 1).clamp_min(1))
    state.turn_trigger_x[env_ids] = geometry[:, 4] + (tread + .5) * geometry[:, 3]
    state.turn_goal[env_ids] = torch.where(sample_uniform() < .5, -torch.pi, torch.pi) * torch.where(sample_uniform() < .5, 1., 2.)
    yaw += torch.pi * reverse
    root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    root[:, 7:13] = 0.
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
    state.reset(env_ids, root[:, :3])
