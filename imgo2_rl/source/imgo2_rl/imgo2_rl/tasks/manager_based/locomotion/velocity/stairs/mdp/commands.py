"""Flat velocity commands and stair commands for walking, pausing and backing downhill."""

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi

from .state import task_state


class StairVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage_index = -1
        self.heading_offset = torch.zeros(env.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        # 父类先为所有待更新环境采样；以下只覆盖楼梯，平地保留原指令。
        state = task_state(self._env)
        sampled_ids = torch.as_tensor(env_ids, device=self.device)
        stairs = state.stairs[sampled_ids]
        ids = sampled_ids[stairs]
        # 用实际 rollout 步数换算新增 PPO 轮数；普通续训恢复阶段，跨任务暖启动从零开始。
        iteration = self.cfg.speed_iteration_offset + self._env.common_step_counter // self.cfg.steps_per_iteration
        for index, (at, xmin, xmax, lateral, yaw, stage_stair_max, stage_turn_rate) in enumerate(self.cfg.speed_stages):
            if index <= self.stage_index or iteration < at:
                continue
            self.stage_index = index
            self.cfg.ranges.lin_vel_x = (xmin, xmax)
            self.cfg.ranges.lin_vel_y = (-lateral, lateral)
            self.cfg.ranges.ang_vel_z = (-yaw, yaw)
            print(f"[stairs] speed stage {index} at curriculum iteration {iteration}, "
                  f"flat vx=[{xmin}, {xmax}], stair |vx|≤{stage_stair_max}, turn |wz|={stage_turn_rate}")
        was_stopped = self.is_standing_env[ids].clone()
        super()._resample_command(env_ids)
        if self.stage_index >= 0:
            # 同时推前后和侧向摇杆时，按比例缩放，维持方向和本阶段水平合速度上限。
            flat = sampled_ids[~stairs]
            xy = self.vel_command_b[flat, :2]
            limit = self.cfg.ranges.lin_vel_x[1]
            norm = torch.linalg.vector_norm(xy, dim=1, keepdim=True)
            self.vel_command_b[flat, :2] = xy * (limit / norm.clamp_min(limit))
        # 三列均在机身坐标系：[前后速度 vx，侧向速度 vy，偏航角速度 wz]。
        # 凹形倒下回合机头朝世界 -X，因此负 vx 仍然沿路线的世界 +X 下楼。
        upper = self.cfg.stair_speed_range[1]
        if self.stage_index >= 0:
            upper = self.cfg.speed_stages[self.stage_index][5]
        speed = torch.empty(len(ids), device=self.device).uniform_(self.cfg.stair_speed_range[0], upper)
        self.vel_command_b[ids, 0] = torch.where(state.reverse_descent[ids], -speed, speed)
        self.vel_command_b[ids, 1:] = 0.
        self.heading_offset[ids] = torch.empty_like(speed).uniform_(
            -self.cfg.stair_heading_offset, self.cfg.stair_heading_offset
        )
        # 模拟松杆；短暂停住后必定重新采到移动，倒下回合恢复负 vx。
        stop = ~was_stopped & (torch.rand_like(speed) < self.cfg.stair_stop_probability)
        self.is_standing_env[ids] = stop
        stopped_ids = ids[stop]
        self.time_left[stopped_ids] = torch.empty(len(stopped_ids), device=self.device).uniform_(
            *self.cfg.stair_stop_duration
        )
        self.vel_command_b[stopped_ids] = 0.

    def _update_command(self):
        super()._update_command()
        state = task_state(self._env)
        turning = state.turn_active
        moving = state.stairs & ~self.is_standing_env & ~turning
        # 正向机头以 0 rad 为中心，倒下以 π 为中心；小偏角模拟遥控微调。
        target = self.heading_offset[moving] + torch.pi * state.reverse_descent[moving]
        # 取最短有符号角差，比例控制后限幅。松杆时父类将三列清零，保留零偏航。
        error = wrap_to_pi(target - self.robot.data.heading_w[moving])
        self.vel_command_b[moving, 2] = (self.cfg.stair_heading_gain * error).clamp(-.5, .5)
        # 转圈阶段覆盖站立或常规重采样，不再把机头拉回 +X。只发机身偏航速度。
        turn_max = self.cfg.speed_stages[self.stage_index][6] if self.stage_index >= 0 else .5
        self.vel_command_b[turning, :2] = 0.
        self.vel_command_b[turning, 2] = state.turn_goal[turning].sign() * turn_max


@configclass
class StairVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type = StairVelocityCommand
    stair_speed_range: tuple[float, float] = (.15, .40)
    steps_per_iteration: int = 24
    speed_iteration_offset: int = 0
    speed_origin_iteration: int = 0  # 保存到运行配置，以便断点恢复时计算本课程已经历的轮数
    # 新增轮次、平地 vx 下/上限、|vy|、|wz|、楼梯行进速度上限、原地转速。
    speed_stages: tuple = (
        (0, -.5, .5, .4, 1., .35, .5),
        (5000, -1., 1., .6, 1.5, .5, .75),
        (7000, -1.5, 1.5, .8, 2., .75, 1.),
        (10000, -2., 2., 1., 3., 1., 1.5),
    )
    stair_heading_gain: float = 1.
    stair_heading_offset: float = .08
    stair_stop_probability: float = .25
    stair_stop_duration: tuple[float, float] = (1., 2.)
