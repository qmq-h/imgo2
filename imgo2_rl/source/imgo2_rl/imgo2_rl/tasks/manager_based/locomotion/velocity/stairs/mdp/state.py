"""Track progress, the upper platform, and the lower landing for each environment."""

import torch

from ..geometry import (
    ASCENT_ONLY, BOTTOM_START, PLATFORM_END, PYRAMID_CENTER_X, START_ON_TOP, pyramid_metadata,
)


def at_support_height(foot_z, body_z, terrain_z):
    feet_above_surface = (foot_z > terrain_z[:, None] - .03) & (foot_z < terrain_z[:, None] + .18)
    body_clearance = body_z - terrain_z
    return feet_above_surface.all(dim=1) & (body_clearance > .20) & (body_clearance < .45)


class StairTaskState:
    def __init__(self, env):
        self.env = env
        cfg = env.scene.terrain.cfg.terrain_generator
        self.table = torch.tensor(
            [
                [pyramid_metadata(cfg, row, column) for column in range(cfg.num_cols)]
                for row in range(cfg.num_rows)
            ],
            dtype=torch.float32,
            device=env.device,
        )
        self.foot_ids, foot_names = env.scene["robot"].find_bodies(".*_FOOT")
        if len(self.foot_ids) != 4:
            raise ValueError("stairs task requires exactly four FOOT bodies")
        self.contact_ids, _ = env.scene["contact_forces"].find_bodies(
            foot_names, preserve_order=True
        )
        self.success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.reverse_descent = torch.zeros_like(self.success)
        self.paused_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.turn_episode = torch.zeros_like(self.success)
        self.turn_active = torch.zeros_like(self.success)
        self.turn_done = torch.zeros_like(self.success)
        self.turn_drift = torch.zeros(env.num_envs, device=env.device)
        self.turn_trigger_x = torch.zeros(env.num_envs, device=env.device)
        self.turn_goal = torch.zeros_like(self.turn_trigger_x)
        self.turn_yaw = torch.zeros_like(self.turn_goal)
        self.turn_last_heading = torch.zeros_like(self.turn_goal)
        self.turn_origin = torch.zeros((env.num_envs, 2), device=env.device)
        # 同一路线、难度和正倒方向的普通回合共享成绩；转圈另行统计。
        groups = cfg.num_rows * 4
        self.course_attempts = torch.zeros(groups, dtype=torch.long, device=env.device)
        self.course_wins = torch.zeros_like(self.course_attempts)
        self.course_decision = torch.zeros_like(self.course_attempts)
        self.success_event = torch.zeros_like(self.success)
        self.hold_time = torch.zeros(env.num_envs, device=env.device)
        self.previous_x = torch.zeros_like(self.hold_time)
        self.delta_x = torch.zeros_like(self.hold_time)
        self.high_water_x = torch.zeros_like(self.hold_time)
        self.forward_gain = torch.zeros_like(self.hold_time)
        self.initialized = torch.zeros_like(self.success)
        self.last_step = -1
        self.platform_reached = torch.zeros_like(self.success)
        self.platform_event = torch.zeros_like(self.success)
        self.platform_hold_time = torch.zeros_like(self.hold_time)
        self.left_platform = torch.zeros_like(self.success)

    @property
    def geometry(self):
        terrain = self.env.scene.terrain
        return self.table[terrain.terrain_levels, terrain.terrain_types]

    @property
    def stairs(self):
        return self.geometry[:, 0].bool()

    def height_at(self, xy):
        """Query the actual square step at each point, including off-center feet."""
        data = self.geometry
        shape = (-1,) + (1,) * (xy.ndim - 2)
        cfg = self.env.cfg.scene.terrain.terrain_generator
        center_x = data[:, PYRAMID_CENTER_X].reshape(shape)
        radius = torch.maximum((xy[..., 0] - center_x).abs(), xy[..., 1].abs())
        depth = data[:, 3].reshape(shape)
        count = data[:, 1].reshape(shape)
        half_platform = cfg.min_platform_length / 2.
        outer_radius = half_platform + (count - 1.) * depth
        raised_step = torch.floor((outer_radius - radius) / depth + 1e-5) + 1.
        recessed_step = torch.floor((radius - half_platform) / depth + 1e-5) + 1.
        step = torch.where(data[:, START_ON_TOP].reshape(shape).bool(), recessed_step, raised_step)
        step = torch.minimum(step.clamp_min(0.), count)
        inside_tile = radius <= cfg.size[1] / 2.
        return step * data[:, 2].reshape(shape) * data[:, 0].reshape(shape) * inside_tile

    def reset(self, env_ids, root_positions):
        self.turn_active[env_ids] = False
        self.turn_done[env_ids] = False
        self.turn_drift[env_ids] = 0.
        self.turn_yaw[env_ids] = 0.
        self.paused_steps[env_ids] = 0
        self.success[env_ids] = False
        self.success_event[env_ids] = False
        self.hold_time[env_ids] = 0.0
        self.delta_x[env_ids] = 0.0
        self.previous_x[env_ids] = (
            root_positions[:, 0] - self.env.scene.env_origins[env_ids, 0]
        )
        self.high_water_x[env_ids] = self.previous_x[env_ids]
        self.forward_gain[env_ids] = 0.0
        self.initialized[env_ids] = True
        self.platform_reached[env_ids] = False
        self.platform_event[env_ids] = False
        self.platform_hold_time[env_ids] = 0.
        self.left_platform[env_ids] = False
        # Do not invalidate last_step: other envs retain their terminal-step
        # snapshot until the global counter advances. Resets are per-env.

    def update(self):
        env = self.env
        if self.last_step == env.common_step_counter:
            return self
        robot = env.scene["robot"]
        data = self.geometry
        pos = robot.data.root_pos_w - env.scene.env_origins
        self.delta_x = torch.where(self.initialized, pos[:, 0] - self.previous_x, 0.0)
        self.forward_gain = torch.where(
            self.initialized, (pos[:, 0] - self.high_water_x).clamp_min(0), 0.0
        )
        self.high_water_x = torch.where(
            self.initialized, torch.maximum(self.high_water_x, pos[:, 0]), pos[:, 0]
        )
        self.previous_x = pos[:, 0].clone()
        self.initialized[:] = True
        command = env.command_manager.get_command("base_velocity")
        self.paused_steps += self.stairs & (command == 0.).all(dim=1)
        self._update_turn(data, pos, robot.data.heading_w)
        self._update_success(data, pos)
        self.last_step = env.common_step_counter
        return self

    def _update_turn(self, data, pos, heading):
        # 正负角增量跨 ±π 连续；反向摆动会抵消，不会累计成一个整圈。
        delta = heading - self.turn_last_heading
        self.turn_yaw += torch.atan2(delta.sin(), delta.cos()) * self.turn_active
        start = self.turn_episode & ~self.turn_active & (pos[:, 0] >= self.turn_trigger_x)
        self.turn_origin = torch.where(start[:, None], pos[:, :2], self.turn_origin)
        self.turn_active |= start
        self.turn_last_heading.copy_(heading)
        self.turn_drift = torch.linalg.vector_norm(pos[:, :2] - self.turn_origin, dim=1)
        supported = (self.env.scene["contact_forces"].data.net_forces_w[:, self.contact_ids, 2] > 1.).sum(1) >= 2
        self.turn_done = (self.turn_active & (self.turn_yaw * self.turn_goal.sign() >= self.turn_goal.abs())
                          & supported & (self.turn_drift <= .25) & (pos[:, 0] >= data[:, 4]) & (pos[:, 0] < data[:, 5])
                          & (-self.env.scene["robot"].data.projected_gravity_b[:, 2] > .85))

    def _update_success(self, data, pos):
        env = self.env
        robot = env.scene["robot"]
        feet = robot.data.body_pos_w[:, self.foot_ids] - env.scene.env_origins[:, None, :]
        foot_x, foot_y, foot_z = feet.unbind(dim=-1)
        support = env.scene["contact_forces"].data.net_forces_w[:, self.contact_ids, 2] > 1.
        supported = (support.sum(dim=1) >= 2) & (-robot.data.projected_gravity_b[:, 2] > .85)
        in_route = data[:, 0].bool() & (foot_y.abs() < data[:, 9, None]).all(dim=1)
        from_top = data[:, START_ON_TOP].bool()
        ascent_only = data[:, ASCENT_ONLY].bool()
        hold_s = env.cfg.stairs_success_hold_s - 1e-6

        on_platform = (
            in_route & supported & ~from_top & ~self.turn_episode
            & (foot_x > data[:, 5, None] + .08).all(dim=1)
            & (foot_x < data[:, PLATFORM_END, None] - .04).all(dim=1)
            & at_support_height(foot_z, pos[:, 2], data[:, 6])
        )
        self.platform_hold_time = torch.where(on_platform, self.platform_hold_time + env.step_dt, 0.)
        self.platform_event = on_platform & (self.platform_hold_time >= hold_s) & ~self.platform_reached
        self.platform_reached |= self.platform_event

        self.left_platform |= (
            in_route & supported & ~ascent_only & (from_top | self.platform_reached)
            & (foot_x > data[:, PLATFORM_END, None] + .04).all(dim=1)
            & (foot_z < self.height_at(feet[:, :, :2]) + .18).all(dim=1)
        )
        on_bottom = (
            in_route & supported & self.left_platform
            & (foot_x > data[:, BOTTOM_START, None] + .08).all(dim=1)
            & (foot_x < data[:, 8, None]).all(dim=1)
            & at_support_height(foot_z, pos[:, 2], torch.zeros_like(pos[:, 2]))
        )
        self.hold_time = torch.where(on_bottom, self.hold_time + env.step_dt, 0.)
        bottom_event = on_bottom & (self.hold_time >= hold_s) & ~self.success
        self.success_event = bottom_event | (ascent_only & self.platform_event)
        self.success |= self.success_event


def task_state(env):
    if not hasattr(env, "_stairs_task_state"):
        env._stairs_task_state = StairTaskState(env)
    return env._stairs_task_state
