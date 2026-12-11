#!/usr/bin/env python3
"""Offline real-log roll/gyro band audit (6-8.5 Hz). Standard library only.

Motivation: 2026-11-22 real PPO logs show a 6-8 Hz roll limit cycle that is absent
in StandHold/Passive. This tool reports descriptive band levels, peak frequency and
the command->torque lag used in docs/deployment/real_roll_oscillation_2026-11-22.md.
It never opens hardware, changes config, or treats an unlabelled window as ground truth.
The command->torque fit assumes the current PPO deployment gains kp=25/kd=0.8.
"""
import argparse
from array import array
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

WANTED = (
    ["t_mono_ms", "mode", "cmd_vx", "cmd_vy", "cmd_wz",
     "quat_w", "quat_x", "quat_y", "quat_z", "gyro_x", "gyro_y", "gyro_z"]
    + [f"q_des_{j:02d}" for j in range(12)]
    + [f"q_{j:02d}" for j in range(12)]
    + [f"dq_{j:02d}" for j in range(12)]
    + [f"tau_{j:02d}" for j in range(12)]
)


def read_columns(path):
    with path.open() as stream:
        rows = csv.reader(stream)
        header = next(rows)
        index = {key: i for i, key in enumerate(header)}
        missing = [key for key in WANTED if key not in index]
        if missing:
            raise ValueError(f"{path}: missing columns {missing[:4]}")
        cols = {key: array("d") for key in WANTED}
        bad = 0
        for row in rows:
            if len(row) != len(header):
                bad += 1
                continue
            for key in WANTED:
                cols[key].append(float(row[index[key]]))
    return cols, bad


def rpy(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def biquad_bp(f0, q, fs):
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2 * q)
    b0, b1, b2 = alpha, 0.0, -alpha
    a0, a1, a2 = 1 + alpha, -2 * math.cos(w0), 1 - alpha
    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def lfilter(x, coeffs):
    b0, b1, b2, a1, a2 = coeffs
    y1 = y2 = x1 = x2 = 0.0
    out = array("d", [0.0]) * len(x)
    for i, x0 in enumerate(x):
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[i] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return out


def zero_phase_band(x, f0=7.25, q=3.0, fs=200.0):
    c = biquad_bp(f0, q, fs)
    fwd = lfilter(x, c)
    rev = lfilter(array("d", reversed(fwd)), c)
    return array("d", reversed(rev))


def rms(x, mask, crop=200):
    crop = min(crop, len(x) // 10)
    vals = [x[i] for i in range(crop, len(x) - crop) if mask[i]]
    return math.sqrt(math.fsum(v * v for v in vals) / len(vals)) if vals else None


def p2p(x, mask):
    vals = [x[i] for i in range(len(x)) if mask[i]]
    return max(vals) - min(vals) if vals else None


def windows(mask, nper, hop):
    idx = [i for i, v in enumerate(mask) if v]
    if not idx:
        return []
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            for s in range(start, prev + 1 - nper + 1, hop):
                out.append(s)
            start = i
        prev = i
    for s in range(start, prev + 1 - nper + 1, hop):
        out.append(s)
    return out


def peak_freq(x, mask, fs=200.0, nper=400, hop=200, lo=4.0, hi=12.0):
    starts = windows(mask, nper, hop)
    if not starts:
        return None
    bins = [lo + 0.1 * k for k in range(int((hi - lo) / 0.1) + 1)]
    tw = [[(math.cos(2 * math.pi * f / fs * i), math.sin(2 * math.pi * f / fs * i))
           for i in range(nper)] for f in bins]
    peaks = []
    for s in starts:
        seg = [x[s + i] for i in range(nper)]
        mean = sum(seg) / nper
        seg = [(v - mean) for v in seg]
        # Skip low-amplitude windows so the median describes the oscillation, not noise.
        if math.sqrt(sum(v * v for v in seg) / nper) < 0.5:
            continue
        seg = [v * (0.5 - 0.5 * math.cos(2 * math.pi * i / (nper - 1)))
               for i, v in enumerate(seg)]
        best_f, best_p = bins[0], -1.0
        for f, tab in zip(bins, tw):
            re = im = 0.0
            for v, (c, sn) in zip(seg, tab):
                re += v * c
                im += v * sn
            power = re * re + im * im
            if power > best_p:
                best_p, best_f = power, f
        peaks.append(best_f)
    if not peaks:
        return None
    peaks.sort()
    return dict(n=len(peaks), median=st.median(peaks),
                p10=peaks[int((len(peaks) - 1) * .1)],
                p90=peaks[int((len(peaks) - 1) * .9)])


def mode_stats(t, roll, gyro, mode, cmd, roll_b, gyro_b):
    out = {}
    masks = {
        "PPO_all": [m == 3 for m in mode],
        "PPO_move": [m == 3 and max(abs(vx), abs(vy), abs(wz)) > .02
                     for m, vx, vy, wz in zip(mode, cmd[0], cmd[1], cmd[2])],
        "PPO_zero": [m == 3 and max(abs(vx), abs(vy), abs(wz)) <= .02
                     for m, vx, vy, wz in zip(mode, cmd[0], cmd[1], cmd[2])],
        "StandHold": [m == 2 for m in mode],
        "Passive": [m == 5 for m in mode],
    }
    for name, mask in masks.items():
        if sum(mask) < 500:
            continue
        out[name] = dict(
            n=sum(mask),
            roll_p2p_deg=round(p2p(roll, mask), 3),
            roll_band_rms_deg=round(rms(roll_b, mask, crop=0), 4),
            gyro_rms_rad_s=round(math.sqrt(math.fsum(
                gyro[i] ** 2 for i in range(len(gyro)) if mask[i]) / sum(mask)), 4),
            gyro_band_rms_rad_s=round(rms(gyro_b, mask, crop=0), 4),
        )
    return out


def lag_fit(t, cols, mode, cmd, max_ms=40.0, step_ms=2.5):
    moving = [m == 3 and max(abs(vx), abs(vy), abs(wz)) > .02
              for m, vx, vy, wz in zip(mode, cmd[0], cmd[1], cmd[2])]
    picked = [i for i in range(0, len(t), 2) if moving[i]]
    rows = []
    for lag in [step_ms * k for k in range(int(max_ms / step_ms) + 1)]:
        errs = []
        for j in range(12):
            qd, q, dq, tau = (cols[f"q_des_{j:02d}"], cols[f"q_{j:02d}"],
                              cols[f"dq_{j:02d}"], cols[f"tau_{j:02d}"])
            err2 = []
            shift = int(round(lag / 5.0))  # robot.csv is a 5ms grid
            for i in picked:
                k = i - shift
                if k < 0:
                    continue
                pred = 25.0 * (qd[k] - q[i]) + 0.8 * (-dq[i])
                err2.append((tau[i] - pred) ** 2)
            errs.append(math.sqrt(math.fsum(err2) / len(err2)))
        rows.append(dict(lag_ms=lag, mean_rmse_nm=round(sum(errs) / len(errs), 4),
                         per_joint_rmse_nm=[round(v, 4) for v in errs]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cols, bad = read_columns(a.log / "robot.csv")
    n = len(cols["t_mono_ms"])
    raw_t = list(cols["t_mono_ms"])
    t = [(v - raw_t[0]) / 1000.0 for v in raw_t]
    mode = [int(v) for v in cols["mode"]]
    cmd = [cols["cmd_vx"], cols["cmd_vy"], cols["cmd_wz"]]
    roll = [math.degrees(rpy(cols["quat_w"][i], cols["quat_x"][i],
                             cols["quat_y"][i], cols["quat_z"][i])[0]) for i in range(n)]
    gyro = list(cols["gyro_x"])
    roll_b = zero_phase_band(roll)
    gyro_b = zero_phase_band(gyro)
    mask_ppo = [m == 3 for m in mode]
    report = dict(
        directory=str(a.log), rows=n, malformed_rows=bad, duration_s=round(t[-1], 3),
        robot_sha256=hashlib.sha256((a.log / "robot.csv").read_bytes()).hexdigest(),
        band_hz=[6.0, 8.5], filter="4th-order zero-phase biquad BPF f0=7.25 Q=3",
        modes=mode_stats(t, roll, gyro, mode, cmd, roll_b, gyro_b),
        peak_4_12_hz=peak_freq(roll, mask_ppo),
        command_lag_fit=lag_fit(t, cols, mode, cmd),
    )
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["rows", "duration_s", "modes", "peak_4_12_hz"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
