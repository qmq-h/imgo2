"""Phase rewards and the ascending swing terms used by the 11000 checkpoint."""

# 本文件负责计算每项奖励的原始值，每个并行环境返回一个数。
# 权重在上一级的 stairs_env_cfg.py 中设置。REWARD_WEIGHTS 覆盖基础项，
# FLAT_WALK_WEIGHTS 指定平地和楼梯地块各自的有效权重，楼梯专用项用 RewardTermCfg 注册。
# Isaac Lab 每个控制步累加 原始值 × 权重 × env.step_dt。
# 终点和新踏面这类一次性事件除以 step_dt，抵消管理器的时间缩放。
# walking 指向共用步态奖励。task_state 提供当前地块、足端索引和路线进度。

import math
import xml.etree.ElementTree as ET

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply

from ... import mdp as walking
from ..geometry import ASCENT_ONLY, PLATFORM_END, START_ON_TOP
from .state import task_state


def stair_progress(env, command_name, reference_speed=0.3):
    # 在楼梯地块、机身保持直立且收到前进指令时，沿路线 +X 计分。
    state = task_state(env).update()
    command = env.command_manager.get_command(command_name)
    robot = env.scene["robot"]
    pos = (
        robot.data.root_pos_w - env.scene.env_origins
    )  # 机器人当前相对于自身起点的位置
    in_route = pos[:, 1].abs() < state.geometry[:, 9]  # abs(pos_y) < 路线半宽
    upright = -robot.data.projected_gravity_b[:, 2] > 0.7  # 46度
    # 只有超过本回合最远位置的那段距离才加分。按参考速度折算成 0 到 1 的分数。
    # 后退按当步位移扣分，同一段路来回走只在首次经过时拿到前进分。
    forward = (state.forward_gain / (env.step_dt * reference_speed)).clamp(
        0, 1
    )  # forward gain = max(当前 X - 此前到过的最远 X, 0)
    backward = (-state.delta_x / (env.step_dt * reference_speed)).clamp(
        0, 1
    )  # state.delta_x = 当前X-上一帧x
    return (
        (forward - 0.2 * backward)
        * state.stairs
        * in_route
        * upright
        * (command[:, 0].abs() > 0.05)
    )


def feet_height_body(
    env,
    command_name,
    asset_cfg,
    target_height,
    tanh_mult,
    sensor_cfg=SceneEntityCfg("contact_forces", body_names=".*_FOOT"),
):
    # 平地沿用摆动足在机身坐标系里的高度误差。楼梯地块由专用的净空项引导抬脚。
    cost = walking.feet_height_body(
        env, command_name, asset_cfg, target_height, tanh_mult, sensor_cfg
    )
    return cost * ~task_state(env).stairs


def base_height_l2(
    env, target_height, asset_cfg=SceneEntityCfg("robot"), sensor_cfg=None
):
    state = task_state(env)
    robot = env.scene[asset_cfg.name]
    # 平地复用共用奖励，由它处理机身附近的高度射线。
    flat_cost = walking.base_height_l2(env, target_height, asset_cfg, sensor_cfg)

    # 楼梯上分别查询四只脚正下方的踏面高度，再对承重脚所在的踏面取平均。
    # 根节点和足端位置都先减去环境原点，和地形高度使用同一坐标系。
    foot_pos = (
        robot.data.body_pos_w[:, state.foot_ids] - env.scene.env_origins[:, None, :]
    )
    heights = state.height_at(foot_pos[:, :, :2])
    contact = (
        env.scene["contact_forces"].data.net_forces_w[:, state.contact_ids, 2] > 1.0
    )
    count = contact.sum(dim=1)
    support = (heights * contact).sum(dim=1) / count.clamp_min(1)
    root_pos = robot.data.root_pos_w - env.scene.env_origins
    # 四脚都无承重时，改查 base 正下方的踏面。偏差用 base 原点与参考踏面的 Z 差计算。
    support = torch.where(count > 0, support, state.height_at(root_pos[:, :2]))
    # 机身倾斜过大时减弱高度惩罚，避免恢复动作仍被站立高度强约束。
    upright = (-robot.data.projected_gravity_b[:, 2]).clamp(0, 0.7) / 0.7
    stair_cost = (root_pos[:, 2] - support - target_height).square() * upright
    return torch.where(state.stairs, stair_cost, flat_cost)


def turn_success(env):
    # 成功即结束练习，终止同帧跌倒时不给分。
    state = task_state(env).update()
    return (state.turn_done & ~env.termination_manager.terminated).float() / env.step_dt


def platform_success(env):
    # state.py 在凸形高平台首次稳定通过时置位一个控制步，支持独立上楼和完整路线。
    # 失败终止的当步屏蔽奖励。
    event = task_state(env).update().platform_event
    return (event & ~env.termination_manager.terminated).float() / env.step_dt


def bottom_success(env):
    # 凸形全程在对侧平地计分，凹形下楼在中央低平台计分。
    # 独立上楼也会产生 success_event，按 ASCENT_ONLY 屏蔽它的到底奖励。
    state = task_state(env).update()
    event = state.success_event & ~state.geometry[:, ASCENT_ONLY].bool()
    return (event & ~env.termination_manager.terminated).float() / env.step_dt


def high_platform_success(env):
    # 阶高至少 15 cm 时，用同一个登顶事件发放额外奖励。
    height = task_state(env).geometry[:, 2]
    return platform_success(env) * (height >= 0.15)


class _NewTreadReward(ManagerTermBase):
    """Remember each foot’s furthest rewarded tread within this episode."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # 为每个环境的四只脚分别记录本回合已获奖的最大台阶编号。
        self.best_step = torch.zeros(
            (env.num_envs, 4), dtype=torch.long, device=env.device
        )

    def reset(self, env_ids=None):
        selection = slice(None) if env_ids is None else env_ids
        self.best_step[selection] = 0

class AscentFootPlacementReward(_NewTreadReward):
    """Reward the first loaded placement of each foot on each higher tread."""

    def __call__(self, env, command_name):
        state = task_state(env).update()
        robot = env.scene["robot"]
        feet = robot.data.body_pos_w[:, state.foot_ids] - env.scene.env_origins[:, None, :]
        support = env.scene["contact_forces"].data.net_forces_w[:, state.contact_ids, 2] > 5.
        geometry = state.geometry
        ground_z = state.height_at(feet[:, :, :2])
        step = torch.round(ground_z / geometry[:, 2, None].clamp_min(.001)).long()
        # 脚要越过该级立板至少 4 cm、靠近踏面且承重。前进指令结束时停发。
        edge_x = geometry[:, 4, None] + (step - 1) * geometry[:, 3, None]
        clearance = feet[:, :, 2] - ground_z
        eligible = (
            ascending_section(env, state, command_name)
            & ~env.termination_manager.terminated
            & (support.sum(dim=1) >= 2)
        )
        new_tread = (
            eligible[:, None] & support & (step > self.best_step)
            & (feet[:, :, 0] >= edge_x + .04)
            & (feet[:, :, 1].abs() < geometry[:, 9, None])
            & (clearance >= -.015) & (clearance <= .08)
        )
        # 同一脚反复踩同一级只能得一次分，四脚都踩上新一级合计 1 个原始事件。
        self.best_step = torch.where(new_tread, step, self.best_step)
        return new_tread.float().mean(dim=1) / env.step_dt


class DescentFootPlacementReward(_NewTreadReward):
    """Pay each foot only when it takes load on a new, lower tread."""

    def __call__(self, env, command_name, min_step_height):
        state = task_state(env).update()
        geometry = state.geometry
        robot = env.scene["robot"]
        feet = (
            robot.data.body_pos_w[:, state.foot_ids] - env.scene.env_origins[:, None, :]
        )
        # 先检查足端竖向接触力，再用地形高度计算足端与踏面的 Z 差。
        support = (
            env.scene["contact_forces"].data.net_forces_w[:, state.contact_ids, 2] > 5.0
        )
        ground_z = state.height_at(feet[:, :, :2])
        clearance = feet[:, :, 2] - ground_z

        # 沿 +X 从下楼起点算走过几级。普通踏面需要跨过边缘至少 4 cm。
        # 最后一级后的平地也算最后一级，因此只对它放开每阶的边缘余量。
        offset = feet[:, :, 0] - geometry[:, PLATFORM_END, None]
        depth = geometry[:, 3, None]
        step = torch.floor(offset / depth).long() + 1
        last_step = geometry[:, 1, None].long()
        on_tread = (offset >= 0.04) & (
            (offset.remainder(depth) >= 0.04) | (step >= last_step)
        )

        # 凹形从高处出发即可进入下楼判定，凸形全程需先通过登顶判定。
        # 同时检查最低阶高、前进指令、机身姿态、两脚承重和路线范围。
        descending = (
            state.stairs
            & ~geometry[:, ASCENT_ONLY].bool()
            & (geometry[:, START_ON_TOP].bool() | state.platform_reached)
            & (geometry[:, 2] >= min_step_height)
            & (env.command_manager.get_command(command_name)[:, 0].abs() > 0.05)
            & ~env.termination_manager.terminated
            & (-robot.data.projected_gravity_b[:, 2] > 0.75)
            & (support.sum(dim=1) >= 2)
            & (feet[:, :, 1].abs() < geometry[:, 9, None]).all(dim=1)
        )
        loaded_tread = support & on_tread & (clearance >= -0.03) & (clearance <= 0.11)
        step = torch.minimum(step, last_step)
        # 同一只脚须踩到比自己的历史记录更低的台阶。拆成四脚平均后，一只脚贡献该项权重的 1/4。
        new_tread = descending[:, None] & loaded_tread & (step > self.best_step)
        self.best_step = torch.where(new_tread, step, self.best_step)
        return new_tread.float().mean(dim=1) / env.step_dt


def flat_only_orientation(env):
    # 投影重力的 XY 分量表示机身偏离水平的程度，这一项只对平地地块施加惩罚。
    gravity = env.scene["robot"].data.projected_gravity_b
    return gravity[:, :2].square().sum(dim=1) * ~task_state(env).stairs


def _scale_stair_tiles(env, cost, stair_scale):
    # 配置里的实际权重用平地值，楼梯地块乘 楼梯权重 / 平地权重。
    # 这里按整块地形切换，所以楼梯前后的平坦段也使用同一缩放。
    return cost * torch.where(task_state(env).stairs, stair_scale, 1.0)


class StairDiagonalFootfallReward(walking.DiagonalFootfallReward):
    def __call__(self, env, command_name, sensor_cfg, stair_scale):
        # 同一套触地相位计算，进入楼梯地块时放宽时序约束。
        score = super().__call__(env, command_name, sensor_cfg)
        return _scale_stair_tiles(env, score, stair_scale)


def lin_vel_z_l2(env, stair_scale):
    # 约束机身坐标系 Z 方向的速度，平地抑制上下颠簸，楼梯允许更多竖向运动。
    vertical_velocity = env.scene["robot"].data.root_lin_vel_b[:, 2]
    return _scale_stair_tiles(env, vertical_velocity.square(), stair_scale)


def ang_vel_xy_l2(env, stair_scale):
    # 约束横滚和俯仰的角速度，对应机身摇晃得有多快。
    return _scale_stair_tiles(env, walking.ang_vel_xy_l2(env), stair_scale)


def joint_mirror(env, asset_cfg, mirror_joints, stair_scale):
    # 约束配置中成对关节的角度差，平地用它鼓励更对称的步态。
    return _scale_stair_tiles(
        env, walking.joint_mirror(env, asset_cfg, mirror_joints), stair_scale
    )


def feet_air_time_variance(env, sensor_cfg, stair_scale):
    # 惩罚四只脚最近一次腾空时间和接触时间各自的方差，让各腿的摆动和支撑时长更接近。
    return _scale_stair_tiles(
        env, walking.feet_air_time_variance_penalty(env, sensor_cfg), stair_scale
    )


def approach_and_flat_air_time(env, command_name, sensor_cfg, threshold):
    # 平地和凸形楼梯前的接近段用共用步时奖励。接近首阶 45 cm 后切换到楼梯的摆腿项。
    geometry = task_state(env).geometry
    robot = env.scene["robot"]
    x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    approach = ~geometry[:, START_ON_TOP].bool() & (x < geometry[:, 4] - 0.45)
    return walking.feet_air_time(env, command_name, sensor_cfg, threshold) * (
        ~geometry[:, 0].bool() | approach
    )


def ascending_section(env, state, command_name):
    # 上楼摆腿和净空奖励共用同一掩码，从首阶前 45 cm 生效，最迟到平台入口后 40 cm。
    # 还要求从低处起步、尚未登记登顶、处于路线内、收到前进指令且机身未过度倾斜。
    robot = env.scene["robot"]
    root = robot.data.root_pos_w - env.scene.env_origins
    geometry = state.geometry
    return (
        geometry[:, 0].bool()
        & ~geometry[:, START_ON_TOP].bool()
        & ~state.platform_reached
        & (root[:, 0] >= geometry[:, 4] - 0.45)
        & (root[:, 0] <= geometry[:, 5] + 0.40)
        & (root[:, 1].abs() < geometry[:, 9])
        & (env.command_manager.get_command(command_name)[:, 0] > 0.05)
        & (-robot.data.projected_gravity_b[:, 2] > 0.60)
    )


def stair_swing_time(env, command_name):
    # 脚刚落地时，按上一段腾空时间记分。0.12 秒以下为 0，达到 0.30 秒时单脚原始分为 1。
    # 四只脚的原始分求和，由奖励管理器按该项权重和控制步长缩放。
    state = task_state(env)
    sensor = env.scene["contact_forces"]
    landed = sensor.compute_first_contact(env.step_dt)[:, state.contact_ids]
    air_time = sensor.data.last_air_time[:, state.contact_ids]
    duration_bonus = ((air_time - 0.12) / (0.30 - 0.12)).clamp(0.0, 1.0)
    return (duration_bonus * landed).sum(dim=1) * ascending_section(
        env, state, command_name
    )


def read_foot_spheres(asset_path):
    # 从训练使用的 URDF 读取足端碰撞球的局部球心和半径，供净空计算定位足底。
    result = {}
    for link in ET.parse(asset_path).getroot().findall("link"):
        name = link.attrib["name"]
        if not name.endswith("_FOOT"):
            continue
        spheres = [
            item
            for item in link.findall("collision")
            if item.find("geometry/sphere") is not None
        ]
        if len(spheres) != 1:
            raise ValueError(f"{name} requires exactly one foot sphere in {asset_path}")
        sphere = spheres[0]
        origin = sphere.find("origin")
        xyz = (
            tuple(map(float, origin.get("xyz", "0 0 0").split()))
            if origin is not None
            else (0.0, 0.0, 0.0)
        )
        radius = float(sphere.find("geometry/sphere").attrib["radius"])
        if (
            len(xyz) != 3
            or not all(map(math.isfinite, (*xyz, radius)))
            or radius <= 0.0
        ):
            raise ValueError(f"Invalid foot sphere for {name} in {asset_path}")
        result[name] = (*xyz, radius)
    if len(result) != 4:
        raise ValueError(f"Expected four foot spheres in {asset_path}")
    return result


def stair_foot_clearance(env, command_name, foot_spheres):
    state = task_state(env)
    robot = env.scene["robot"]
    sensor = env.scene["contact_forces"]
    # 按仿真的足端顺序缓存几何参数，再用足端姿态把局部球心偏移转到世界坐标。
    spheres = getattr(state, "foot_spheres", None)
    if spheres is None:
        spheres = torch.tensor(
            [foot_spheres[robot.body_names[foot_id]] for foot_id in state.foot_ids],
            dtype=torch.float32,
            device=env.device,
        )
        state.foot_spheres = spheres
    foot_quat = robot.data.body_link_quat_w[:, state.foot_ids]
    offsets = spheres[None, :, :3].expand(foot_quat.shape[0], -1, -1)
    center = robot.data.body_link_pos_w[:, state.foot_ids] + quat_apply(
        foot_quat, offsets
    )
    center = center - env.scene.env_origins[:, None, :]
    radii = spheres[:, 3]
    geometry = state.geometry

    # 用碰撞球后缘的 X 坐标判断脚已跨过几条立板，再找到下一条立板和脚离它的距离。
    first_edge, depth = geometry[:, 4, None], geometry[:, 3, None]
    edge_index = (
        torch.floor((center[:, :, 0] - radii - first_edge) / depth) + 1.0
    ).clamp_min(0.0)
    distance = first_edge + edge_index * depth - center[:, :, 0]
    step_height = geometry[:, 2, None]
    # 球心 Z 减去半径得到足底 Z，以当前踏面为基准。抬到阶高再加 2.5 cm 时分数饱和。
    lift = center[:, :, 2] - radii - edge_index * step_height
    score = (lift / (step_height + 0.025)).clamp(0.0, 1.0).square()
    airborne = sensor.data.current_air_time[:, state.contact_ids] > 0.0
    moving_forward = robot.data.body_lin_vel_w[:, state.foot_ids, 0] > 0.06
    # 只给靠近立板且向前摆动的足端计分。四足全部腾空时整项为 0。
    approaching_edge = (
        (edge_index < geometry[:, 1, None])
        & (distance <= 0.18)
        & (distance >= -radii)
        & (center[:, :, 1].abs() < geometry[:, 9, None])
    )
    return (
        (score * airborne * moving_forward * approaching_edge).mean(dim=1)
        * (~airborne).any(dim=1)
        * ascending_section(env, state, command_name)
    )
