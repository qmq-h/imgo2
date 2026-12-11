"""Run-separated, normalized GO-8010 25/0.8 identification. Never edits inputs."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "imgo2_rl/scripts/tools"))
from audit_go8010_kp25 import RUNS, sha


class NormalizedActuator(nn.Module):
    def __init__(self, mean, scale, ymean, yscale):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("ymean", torch.as_tensor(ymean, dtype=torch.float32))
        self.register_buffer("yscale", torch.as_tensor(yscale, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(6, 32), nn.Softsign(), nn.Linear(32, 32),
                                 nn.Softsign(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.scale) * self.yscale + self.ymean


def load_samples(path, age_midpoint=.5):
    d = pd.read_csv(path)
    t = d.t_mono_ms.to_numpy()
    assert np.all(np.diff(t) > 0)
    col = lambda k: d[[f"{k}_{i:02d}" for i in range(12)]].to_numpy()
    mask = ((d["mode"] == 3) & (d.valid_mask == 4095) & (d.err_mask == 0) & (d.clamped == 0)).to_numpy()
    stages = {"healthy": int(mask.sum())}
    mask &= np.all((col("kp") == 25) & np.isclose(col("kd"), .8, atol=1e-6, rtol=0), axis=1)
    stages["all_axis_pd"] = int(mask.sum())
    mask &= np.all((col("dq_des") == 0) & (col("tau_ff") == 0), axis=1)
    for k in ("q_des", "q", "dq", "tau", "age"):
        mask &= np.isfinite(col(k)).all(axis=1)
    stages["finite_zero_targets"] = int(mask.sum())
    # Break every mode/gain/health/tick/gen/time discontinuity. No window crosses it.
    breaks = ~mask
    breaks[1:] |= (np.diff(d.tick) != 1) | (np.diff(d.gen) != 0) | (np.diff(t) > 8)
    segment = np.cumsum(breaks)
    result = {}
    for kind, name in enumerate(("hip", "thigh", "shank")):
        xs, ys, indices, axes, lags, spans, ambiguity = [], [], [], [], [], [], []
        for axis in range(kind, 12, 3):
            age = col("age")[:, axis]
            rx = t - age - age_midpoint
            cmd = np.searchsorted(t, rx, side="right") - 1
            safe = np.clip(cmd, 0, len(t)-1)
            valid = mask & (age >= 0) & (age <= 5) & (cmd >= 0) & (cmd < np.arange(len(t)))
            valid &= mask[safe] & (segment[safe] == segment) & (rx - t[safe] <= 8)
            # A strictly advancing host estimate is only a proxy for new feedback.
            valid[1:] &= (np.diff(rx) >= 2) & (np.diff(rx) <= 8)
            ends = np.flatnonzero(valid)
            # Pick causal measurement history nearest 0/5/10 ms (<= 2 ms mismatch).
            # Work within monotonic valid segments rather than search unsorted rx.
            h = ends[:, None] - np.arange(3)[None, :]
            ok = (h[:, -1] >= 0)
            h = np.maximum(h, 0)
            ok &= valid[h].all(axis=1) & (segment[h] == segment[ends, None]).all(axis=1)
            span = rx[ends, None] - rx[h]
            ok &= (np.abs(span - np.array([0, 5, 10])) <= 2).all(axis=1)
            h, ends, span = h[ok], ends[ok], span[ok]
            error = col("q_des")[safe, axis] - col("q")[:, axis]
            vel = col("dq")[:, axis]
            x = np.concatenate((error[h], vel[h]), axis=1)
            y = col("tau")[ends, axis, None]
            xs.append(x); ys.append(y); indices.append(ends); axes.append(np.full(len(ends), axis))
            lags.extend((rx[ends] - t[safe[ends]]).tolist())
            spans.extend(span[:, 1:].tolist())
            lo = np.searchsorted(t, t[ends] - age[ends] - 1, side="right") - 1
            hi = np.searchsorted(t, t[ends] - age[ends], side="right") - 1
            ambiguity.extend((lo != hi).tolist())
        x, y = np.concatenate(xs).astype("float32"), np.concatenate(ys).astype("float32")
        if not len(x):
            raise ValueError(f"No {name} windows in {path}")
        result[name] = (torch.from_numpy(x), torch.from_numpy(y),
                        dict(row=np.concatenate(indices), axis=np.concatenate(axes)))
        stages[name] = dict(windows=len(x), command_lag_ms_percentiles=np.percentile(lags, [0, 50, 95, 100]).tolist(),
                            history_ms_percentiles=np.percentile(spans, [0, 50, 100], axis=0).tolist(),
                            age_bin_command_ambiguous=int(sum(ambiguity)))
    return result, stages


def metrics(pred, y):
    e = pred-y
    return dict(rmse_nm=e.square().mean().sqrt().item(), mae_nm=e.abs().mean().item(),
                p99_nm=torch.quantile(e.abs(), .99).item(), max_nm=e.abs().max().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--age-midpoint", type=float, default=.5)
    a = p.parse_args()
    if a.epochs < 1 or not 0 < a.age_midpoint < 1:
        p.error("positive epochs and age midpoint within (0,1) required")
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(42); torch.use_deterministic_algorithms(True)
    paths = {role: ROOT / "imgo2_deploy/logs" / folder / "robot.csv" for role, folder in RUNS.items()}
    fingerprints = {k: sha(v) for k, v in paths.items()}
    assert len(set(fingerprints.values())) == len(paths)
    config = dict(seed=42, epochs=a.epochs, batch=1024, lr=.0008, device="cpu", threads=1,
                  architecture="6-32-32-1 Softsign; independent hip/thigh/shank", kp=25, kd=.8,
                  history_ms=[0, 5, 10], history_tolerance_ms=2, age_midpoint_ms=a.age_midpoint,
                  features=["e0", "e_minus5ms", "e_minus10ms", "dq0", "dq_minus5ms", "dq_minus10ms"],
                  paths={k:str(v.relative_to(ROOT)) for k,v in paths.items()}, sha256=fingerprints,
                  normalization="train only mean/std; physical Nm output embedded in TorchScript",
                  selection="minimum validation MSE, independent tests loaded only after all models frozen",
                  python=sys.executable, torch=torch.__version__, numpy=np.__version__,
                  script_sha256=sha(Path(__file__)))
    (out/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    train, tr_filter = load_samples(paths["train"], a.age_midpoint)
    val, va_filter = load_samples(paths["validation"], a.age_midpoint)
    filters = dict(train=tr_filter, validation=va_filter)
    report = {}
    for name in train:
        x,y,ix = train[name]; xv,yv,iv = val[name]
        mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
        ym, ys = y.mean(0), y.std(0, unbiased=False).clamp_min(1e-5)
        norm = dict(x_mean=mean.tolist(), x_std=scale.tolist(), y_mean=ym.tolist(), y_std=ys.tolist())
        (out/f"{name}_normalization.json").write_text(json.dumps(norm, indent=2)+"\n")
        np.savez_compressed(out/f"{name}_indices.npz", train_row=ix["row"], train_axis=ix["axis"],
                            validation_row=iv["row"], validation_axis=iv["axis"])
        model=NormalizedActuator(mean, scale, ym, ys)
        opt=torch.optim.Adam(model.parameters(), lr=.0008)
        best=float("inf"); best_epoch=0
        with (out/f"{name}_loss.csv").open("w") as f:
            w=csv.writer(f); w.writerow(["epoch", "train_mse_nm2", "validation_mse_nm2"])
            for epoch in range(1,a.epochs+1):
                model.train()
                for batch in torch.randperm(len(x)).split(1024):
                    loss=((model(x[batch])-y[batch])/ys).square().mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    tl=(model(x)-y).square().mean().item(); vl=(model(xv)-yv).square().mean().item()
                w.writerow([epoch,tl,vl]); f.flush()
                if vl < best:
                    best=vl; best_epoch=epoch
                    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                                    validation_mse_nm2=vl, normalization=norm), out/f"{name}_best.pth")
                    torch.jit.script(model).save(str(out/f"{name}.pt"))
                if epoch % 10 == 0 or epoch == 1:
                    print(name,epoch,round(tl,5),round(vl,5),"best",best_epoch,flush=True)
        reloaded=torch.jit.load(str(out/f"{name}.pt"))
        with torch.no_grad():
            frozen=model.load_state_dict(torch.load(out/f"{name}_best.pth", weights_only=False)["model"])
            torch.testing.assert_close(model(xv), reloaded(xv), rtol=0, atol=0)
            report[name]=dict(best_epoch=best_epoch, sha256=sha(out/f"{name}.pt"),
                              validation=dict(network=metrics(reloaded(xv),yv),pd=metrics(25*xv[:,:1]-.8*xv[:,3:4],yv)))
    # Test data neither affect normalization nor checkpoint selection.
    for role in ("test_backward","test_forward"):
        data, filters[role]=load_samples(paths[role], a.age_midpoint)
        for name,(x,y,ix) in data.items():
            net=torch.jit.load(str(out/f"{name}.pt"))
            with torch.no_grad(): pred=net(x)
            assert torch.isfinite(pred).all()
            report[name][role]=dict(network=metrics(pred,y),pd=metrics(25*x[:,:1]-.8*x[:,3:4],y),
                                    axes={str(i):dict(network=metrics(pred[ix["axis"]==i],y[ix["axis"]==i]),
                                                       pd=metrics(25*x[ix["axis"]==i,:1]-.8*x[ix["axis"]==i,3:4],y[ix["axis"]==i]))
                                          for i in sorted(set(ix["axis"].tolist()))})
    (out/"filter_report.json").write_text(json.dumps(filters,indent=2)+"\n")
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    assert all(sha(paths[k])==v for k,v in fingerprints.items())
    print(out,flush=True)


if __name__=="__main__":
    main()
