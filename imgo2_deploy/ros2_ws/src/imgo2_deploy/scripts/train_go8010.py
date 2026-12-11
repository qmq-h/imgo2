"""Train joint-type actuator networks on two separate Imgo2 robot.csv runs."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from actuator_net import Config, build_mlp

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "imgo2_deploy/logs/nov23_pd_comparison/source"
GROUPS = (("hip", 20, 1.6), ("thigh", 23, 1.4), ("shank", 23, 1.4))


def default_csv(name):
    return SOURCE / name / ("2026-11-23_" + name) / "robot.csv"


def samples(path):
    df = pd.read_csv(path)
    joints = json.loads(path.with_name("meta.json").read_text())["joints"]
    times = df.t_mono_ms.to_numpy()
    if len(times) < 4 or not np.all(np.diff(times) > 0):
        raise ValueError(f"Invalid monotonic timestamps in {path}")
    base = ((df["mode"] == 3) & (df.valid_mask == 4095) & (df.err_mask == 0)
            & (df.clamped == 0)).to_numpy()
    gen = df.gen.to_numpy()
    tick = df.tick.to_numpy()
    result = {}
    for kind, (name, kp, kd) in enumerate(GROUPS):
        axes = [j["index"] for j in joints if j["label"].endswith(f"_{kind}")]
        if len(set(axes)) != 4:
            raise ValueError(f"Invalid {name} mapping in {path}")
        inputs, labels = [], []
        for axis in axes:
            def col(key):
                return df[f"{key}_{axis:02d}"].to_numpy()

            # age is rounded down to ms; use its bin midpoint. Never pair a
            # feedback sample with the command submitted on that same row.
            rx = times - col("age") - 0.5
            cmd = np.searchsorted(times, rx, side="right") - 1
            idx = np.arange(len(df))
            valid = base & (col("kp") == kp) & np.isclose(col("kd"), kd)
            valid &= (col("tau_ff") == 0) & (col("dq_des") == 0)
            valid &= (col("age") >= 0) & (col("age") <= 5)
            cmd = np.clip(cmd, 0, len(df) - 1)
            # Require all rows between command and feedback to be valid.
            breaks = np.cumsum(~valid)
            same_run = (gen[cmd] == gen) & (breaks[cmd] == breaks)
            valid = valid & valid[cmd] & same_run & (cmd < idx) & (rx-times[cmd] <= 8)
            error, vel, tau = col("q_des")[cmd] - col("q"), col("dq"), col("tau")
            valid &= np.isfinite(error) & np.isfinite(vel) & np.isfinite(tau)
            gaps = np.diff(rx)
            adjacent = ((gaps >= 2) & (gaps <= 8) & (np.diff(tick) == 1)
                        & (gen[1:] == gen[:-1]) & (np.diff(times) <= 8))
            end = np.flatnonzero(valid[2:] & valid[1:-1] & valid[:-2]
                                 & adjacent[1:] & adjacent[:-1]) + 2
            history = end[:, None] - np.arange(3)
            inputs.append(np.column_stack((error[history], vel[history])))
            labels.append(tau[end, None])
        x, y = (torch.from_numpy(np.concatenate(a).astype("float32")) for a in (inputs, labels))
        if not len(x):
            raise ValueError(f"No usable {name} windows in {path}; check gains and timing")
        result[name] = x, y
    return result


def metrics(pred, y):
    err = pred - y
    return dict(rmse=err.square().mean().sqrt().item(),
                p99_abs_error=torch.quantile(err.abs(), 0.99).item(),
                max_abs_error=err.abs().max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=default_csv("20-55-58_7479"))
    parser.add_argument("--validation", type=Path, default=default_csv("21-01-07_8735"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.train.samefile(args.validation):
        parser.error("Use positive epochs and separate train/validation runs")
    train, validation = samples(args.train), samples(args.validation)
    output = args.output or ROOT / "imgo2_deploy/logs/go8010_actuator" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    report = dict(train=str(args.train), validation=str(args.validation), epochs=args.epochs, groups={})
    for name, kp, kd in GROUPS:
        x, y = train[name]
        xv, yv = validation[name]
        model = build_mlp(Config())
        opt = torch.optim.Adam(model.parameters(), lr=8e-4)
        for epoch in range(args.epochs):
            for batch in torch.randperm(len(x)).split(512):
                loss = (model(x[batch]) - y[batch]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        path = output / f"{name}.pt"
        torch.jit.script(model.eval()).save(str(path))
        with torch.no_grad():
            pred = torch.jit.load(str(path))(xv)
            torch.testing.assert_close(pred, model(xv))
            if not torch.isfinite(pred).all():
                raise ValueError(f"Nonfinite {name} predictions")
            stats = dict(train_windows=len(x), validation_windows=len(xv),
                         network=metrics(pred, yv), pd=metrics(kp*xv[:, :1]-kd*xv[:, 3:4], yv),
                         peak_pred_nm=pred.abs().max().item())
            report["groups"][name] = stats
            print(name, stats, flush=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
