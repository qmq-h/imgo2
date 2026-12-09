"""Compare PPO checkpoints on the same frozen stair course and flat gait tests."""

import argparse
import hashlib
import inspect
import json
import math
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median, pstdev

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--seed", type=int, default=8042)
parser.add_argument("--seconds", type=float, default=70.)
parser.add_argument("--levels", type=int, nargs="+", default=list(range(10)))
parser.add_argument("--history-length", type=int, default=1, help="Number of actor observation frames used in training.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not math.isfinite(args.seconds) or args.seconds < .04:
    parser.error("Require a finite duration of at least two control steps.")
if len(set(args.levels)) != len(args.levels) or not all(0 <= i < 10 for i in args.levels):
    parser.error("Require unique levels in [0, 9].")
if args.history_length < 1:
    parser.error("history-length must be positive")
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_rl import rsl_rl
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, wrap_to_pi
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from packaging.version import Version
from rsl_rl.runners import OnPolicyRunner

import imgo2_rl.tasks  # noqa: F401
from imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.geometry import (
    ASCENT_ONLY, DEFAULT_STEP_COUNTS, DEFAULT_STEP_HEIGHTS, START_ON_TOP,
)
from imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards import read_foot_spheres
from imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.state import task_state


TASK = "Imgo2-stair-course-ppo"
SPEEDS = (.25, .32, .40)
FLAT_START_S = 1.
FLAT_END_S = 5.
FLAT_CHECK_S = 10.


def touchdown_indices(contacts):
    return [
        [
            i for i in range(2, len(contacts) - 1)
            if not (contacts[i - 2][foot] or contacts[i - 1][foot])
            and contacts[i][foot] and contacts[i + 1][foot]
        ]
        for foot in range(4)
    ]


def flat_stride_metrics(contacts, clearance, events, dt):
    """Measure same-foot cycles and the peak of each complete swing."""
    periods, peaks = [], []
    for foot, landings in enumerate(events):
        periods.append([
            (b - a) * dt for a, b in zip(landings, landings[1:])
            if .1 <= (b - a) * dt <= 1.5
        ])
        foot_peaks = []
        for touchdown in landings:
            start = touchdown - 1
            while start >= 0 and not contacts[start][foot]:
                start -= 1
            if start >= 1 and contacts[start - 1][foot]:
                foot_peaks.append(max(clearance[start + 1:touchdown, foot]).item())
        peaks.append(foot_peaks)
    all_periods = [period for leg in periods for period in leg]
    all_peaks = [peak for leg in peaks for peak in leg]
    return {
        "stride_frequency_hz": 1. / median(all_periods) if all_periods else None,
        "swing_clearance_peak_mean_m": fmean(all_peaks) if all_peaks else None,
        "per_foot_stride_frequency_hz": [1. / median(leg) if leg else None for leg in periods],
        "per_foot_swing_clearance_m": [fmean(leg) if leg else None for leg in peaks],
    }


def diagonal_timing(events, dt):
    """Match landings within 0.2 s after suppressing single-frame contact glitches."""
    pairs = ((0, 3), (1, 2))  # FL/RR and FR/RL
    errors, midpoints = [], []
    for group, (left, right) in enumerate(pairs):
        a = b = 0
        while a < len(events[left]) and b < len(events[right]):
            first, second = events[left][a], events[right][b]
            if abs(first - second) * dt <= .20:
                errors.append(abs(first - second) * dt)
                midpoints.append(((first + second) * dt / 2., group))
                a += 1
                b += 1
            elif first < second:
                a += 1
            else:
                b += 1
    midpoints.sort()
    gaps = [b[0] - a[0] for a, b in zip(midpoints, midpoints[1:]) if a[1] != b[1]]
    total = sum(map(len, events))
    return {
        "diagonal_landing_median_s": median(errors) if errors else None,
        "diagonal_landing_matched_fraction": 2 * len(errors) / total if total else None,
        "alternating_gap_cv": pstdev(gaps) / fmean(gaps) if len(gaps) >= 3 and fmean(gaps) > 0. else None,
    }


def evaluate(env, runner, agent, seed, rows, columns, speeds):
    core = env.unwrapped
    core.seed(seed)
    env.reset()
    state = task_state(core)
    layout = state.geometry.clone()
    stairs = layout[:, 0].bool()
    flat_ids = torch.nonzero(~stairs, as_tuple=True)[0]
    robot = core.scene["robot"]
    contact_sensor = core.scene["contact_forces"]
    _, foot_names = robot.find_bodies(".*_FOOT")
    foot_order = [foot_names.index(f"{name}_FOOT") for name in ("FL", "FR", "RL", "RR")]
    contact_ids = [state.contact_ids[i] for i in foot_order]
    foot_ids = [state.foot_ids[i] for i in foot_order]
    spheres = read_foot_spheres(core.cfg.scene.robot.spawn.asset_path)
    spheres = torch.tensor([spheres[robot.body_names[i]] for i in foot_ids], device=core.device)
    command = core.command_manager.get_term("base_velocity")
    command.vel_command_b[:, 0] = speeds
    command.vel_command_b[:, 1] = 0.
    use_history = args.history_length > 1
    if use_history:
        # Re-prime all frames after applying the fixed speed so the first
        # action sees the same command as the rest of the evaluation.
        core.observation_manager.reset()
    obs = core.observation_manager.compute(update_history=use_history)
    assert obs["policy"].shape == (core.num_envs, 45 * args.history_length)
    policy = runner.get_inference_policy(device=core.device)

    manager = core.termination_manager
    finished = torch.zeros_like(stairs)
    failed = finished.clone()
    fell = finished.clone()
    elapsed = torch.full_like(speeds, args.seconds)
    reached = torch.zeros((3, core.num_envs), device=core.device, dtype=torch.bool)
    steps = round(args.seconds / core.step_dt)
    flat_samples, flat_contacts, flat_clearances, flat_valid = [], [], [], []
    original_reset = state.reset
    seconds = 0.

    def capture_active(ids):
        reached[0, ids] |= state.platform_reached[ids]
        reached[1, ids] |= state.left_platform[ids]
        reached[2, ids] |= state.success[ids]

    def record_before_reset(env_ids, root_positions):
        ids = env_ids[~finished[env_ids]]
        capture_active(ids)
        failed[ids] = manager.terminated[ids]
        fell[ids] = (manager.get_term("fallen") | manager.get_term("illegal_contact"))[ids]
        elapsed[ids] = seconds
        finished[ids] = True
        original_reset(env_ids, root_positions)

    state.reset = record_before_reset
    try:
        with torch.inference_mode():
            for step in range(steps):
                seconds = (step + 1) * core.step_dt
                action = policy(obs)
                if agent.clip_actions is not None:
                    action = action.clamp(-agent.clip_actions, agent.clip_actions)
                if FLAT_START_S < seconds <= FLAT_END_S:
                    contact = contact_sensor.data.current_contact_time[flat_ids][:, contact_ids] > 0.
                    foot_speed = robot.data.body_lin_vel_w[flat_ids][:, foot_ids, :2].norm(dim=-1)
                    slip = (foot_speed * contact).sum(dim=1) / contact.sum(dim=1).clamp_min(1)
                    foot_quat = robot.data.body_link_quat_w[flat_ids][:, foot_ids]
                    offsets = spheres[None, :, :3].expand(len(flat_ids), -1, -1)
                    center_z = robot.data.body_link_pos_w[flat_ids][:, foot_ids, 2] + quat_apply(foot_quat, offsets)[..., 2]
                    flat_clearances.append(
                        center_z - spheres[None, :, 3] - core.scene.env_origins[flat_ids, 2, None]
                    )
                    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w[flat_ids])
                    flat_samples.append(torch.stack((
                        robot.data.root_pos_w[flat_ids, 2],
                        robot.data.root_lin_vel_w[flat_ids, 2],
                        robot.data.root_ang_vel_b[flat_ids, :2].norm(dim=1),
                        (robot.data.root_lin_vel_b[flat_ids, 0] - speeds[flat_ids]).abs(),
                        slip,
                        torch.rad2deg(wrap_to_pi(roll)),
                        torch.rad2deg(wrap_to_pi(pitch)),
                    ), dim=1))
                    flat_contacts.append(contact)
                    flat_valid.append(~finished[flat_ids])
                obs, _, _, _, _ = env.step(action)
                if step % 100 == 0:
                    assert torch.isfinite(obs["policy"]).all(), "Non-finite actor observations"
                    if (finished | (~stairs & (seconds >= FLAT_CHECK_S))).all():
                        break
        capture_active(torch.nonzero(~finished, as_tuple=True)[0])
    finally:
        state.reset = original_reset

    results = []
    tensors = (columns, rows, layout[:, 1], layout[:, 2], layout[:, 3], speeds, stairs,
               layout[:, START_ON_TOP].bool(), layout[:, ASCENT_ONLY].bool(), *reached, failed, fell, elapsed)
    for values in zip(*(tensor.tolist() for tensor in tensors), strict=True):
        col, row, count, height, tread, speed, is_stair, starts_top, ascent_only, top, left, success, fail, fall, duration = values
        role = "flat"
        if is_stair:
            role = "ascent" if ascent_only else "top" if starts_top else "course"
        results.append({
            "column": col, "level": args.levels[row], "steps": int(count),
            "height_cm": round(100 * height) if is_stair else 0, "tread_m": round(tread, 2),
            "command_m_s": round(speed, 2), "role": role,
            "reached_platform": top, "cleared_first_drop": left, "reached_bottom": success and not ascent_only,
            "passed": bool(is_stair and success and not fail), "terminated": fail,
            "fell_or_base_contact": fall if is_stair else fall and duration <= FLAT_CHECK_S,
            "termination_s": round(duration, 3) if fail else None,
        })
    if flat_samples:
        samples = torch.stack(flat_samples, dim=1).cpu()
        contacts = torch.stack(flat_contacts, dim=1).cpu()
        clearances = torch.stack(flat_clearances, dim=1).cpu()
        valid = torch.stack(flat_valid, dim=1).cpu()
        for i, env_id in enumerate(flat_ids.tolist()):
            valid_samples = samples[i, valid[i]]
            result = results[env_id]
            result["flat_measured_s"] = len(valid_samples) * core.step_dt
            if len(valid_samples) < .5 / core.step_dt:
                continue
            z, vz, angular_xy, track_err, slip, roll, pitch = valid_samples.unbind(dim=1)
            contact_list = contacts[i, valid[i]].tolist()
            events = touchdown_indices(contact_list)
            result.update(
                flat_height_std_m=z.std(unbiased=False).item(),
                flat_vz_rms_m_s=vz.square().mean().sqrt().item(),
                flat_roll_pitch_rate_rms_rad_s=angular_xy.square().mean().sqrt().item(),
                flat_vx_mae_m_s=track_err.mean().item(),
                flat_stance_slip_m_s=slip.mean().item(),
                flat_roll_std_deg=roll.std(unbiased=False).item(),
                flat_pitch_std_deg=pitch.std(unbiased=False).item(),
                **diagonal_timing(events, core.step_dt),
                **flat_stride_metrics(contact_list, clearances[i, valid[i]], events, core.step_dt),
            )
    return results


def load_checkpoint(runner, path, device):
    installed = version("rsl-rl-lib")
    with tempfile.TemporaryDirectory(prefix="imgo2-stairs-eval-") as directory:
        load_path = str(path)
        if Version(installed) >= Version("5.0.0"):
            from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_checkpoint

            private_copy = Path(directory) / path.name
            shutil.copy2(path, private_copy)
            load_path = handle_deprecated_rsl_rl_checkpoint(private_copy, installed)
        if "load_cfg" in inspect.signature(runner.load).parameters:
            runner.load(load_path, load_cfg={"actor": True, "critic": True, "iteration": True}, map_location=device)
        else:
            runner.load(load_path, load_optimizer=False, map_location=device)


def main():
    cfg = parse_env_cfg(TASK, device=args.device)
    if args.history_length > 1:
        cfg.observations.policy.history_length = args.history_length
    geometry = cfg.scene.terrain.terrain_generator
    geometry.num_rows = len(args.levels)
    geometry.step_counts = tuple(DEFAULT_STEP_COUNTS[level] for level in args.levels)
    geometry.step_heights = tuple(DEFAULT_STEP_HEIGHTS[level] for level in args.levels)
    per_column = geometry.num_rows * len(SPEEDS)
    cfg.scene.num_envs = geometry.num_cols * per_column
    cfg.seed = args.seed
    # Historical benchmark uses fixed forward commands and forward-facing starts.
    cfg.stair_turn_probability = 0.
    cfg.commands.base_velocity.speed_stages = ()
    cfg.stair_reverse_descent_probability = 0.
    cfg.commands.base_velocity.stair_stop_probability = 0.
    cfg.commands.base_velocity.stair_heading_offset = 0.
    cfg.stairs_enable_curriculum = False
    cfg.stair_course_keep_high_stairs = False
    cfg.observations.policy.enable_corruption = False
    cfg.scene.terrain.visual_material = None
    cfg.scene.sky_light.spawn.texture_file = None
    cfg.events.randomize_rigid_body_material = None
    cfg.events.randomize_rigid_body_mass_base = None
    cfg.events.randomize_rigid_body_mass_others = None
    cfg.events.randomize_com_positions = None
    cfg.events.randomize_actuator_gains = None
    for name, event in vars(cfg.events).items():
        if getattr(event, "mode", None) == "interval":
            setattr(cfg.events, name, None)
    cfg.commands.base_velocity.resampling_time_range = (1000., 1000.)
    cfg.commands.base_velocity.rel_standing_envs = 0.
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    adapt_runner_cfg = getattr(rsl_rl, "handle_deprecated_rsl_rl_cfg", None)
    if adapt_runner_cfg is not None:
        agent = adapt_runner_cfg(agent, version("rsl-rl-lib"))
    env = gym.make(TASK, cfg=cfg)
    try:
        core = env.unwrapped
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=core.device)
        terrain = core.scene.terrain
        indices = torch.arange(core.num_envs, device=core.device)
        columns = terrain.terrain_types.clone()
        rows = (indices % per_column) % geometry.num_rows
        speeds = torch.tensor(SPEEDS, device=core.device)[indices % per_column // geometry.num_rows]
        assert torch.equal(columns, indices // per_column)
        terrain.terrain_levels[:] = rows
        terrain.env_origins[:] = terrain.terrain_origins[rows, columns]
        assert torch.equal(core.scene.env_origins, terrain.env_origins)
        checkpoint = args.checkpoint.resolve()
        load_checkpoint(runner, checkpoint, core.device)
        print(f"EVAL_BEGIN {checkpoint} seed={args.seed} environments={core.num_envs}", flush=True)
        episodes = evaluate(env, runner, agent, args.seed, rows, columns, speeds)
        payload = {
            "task": TASK, "terrain": "pyramid_stairs", "seconds": args.seconds, "checkpoint": str(checkpoint),
            "actor_history_length": args.history_length,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "iteration": runner.current_learning_iteration,
            "seed": args.seed, "episodes": episodes,
        }
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)
        print(f"EVAL_COMPLETE {checkpoint.name} seed={args.seed} episodes={len(episodes)}", flush=True)
    finally:
        env.close()


try:
    main()
finally:
    app.close()
