"""Standard-library inventory of original robot logs and all-axis 25/0.8 rows."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = {
    "train": "new_motion_20261121_source/2026-11-20_17-29-01_9092_ground",
    "validation": "new_motion_20261121_source/2026-11-20_17-37-21_10489_ground",
    "test_backward": "nov22_174106_unassisted/source/2026-11-22_17-41-06_5160",
    "test_forward": "2026-11-08_22-40-31_15337",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(path):
    meta_path = path.with_name("meta.json")
    meta = json.loads(meta_path.read_text())
    expected = [f"leg_{leg}_{k}" for leg in ("fl", "fr", "bl", "br") for k in range(3)]
    mapping = {int(j["index"]): j["label"] for j in meta["joints"]}
    if mapping != dict(enumerate(expected)):
        raise ValueError(f"Unrecognized logical joint mapping: {path}")
    result = dict(path=str(path.relative_to(ROOT)), sha256=sha(path), meta_sha256=sha(meta_path),
                  rows=0, ppo=0, healthy=0, all_axis_pd=0, zero_targets=0, finite=0,
                  timestamp_strict=True, gains={}, min_s=None, max_s=None)
    previous = -math.inf
    with path.open() as f:
        for row in csv.DictReader(f):
            result["rows"] += 1
            t = float(row["t_mono_ms"])
            result["timestamp_strict"] &= t > previous
            previous = t
            if result["min_s"] is None:
                result["min_s"] = t / 1000
            result["max_s"] = t / 1000
            if int(row["mode"]) != 3:
                continue
            result["ppo"] += 1
            gains = tuple((float(row[f"kp_{j:02d}"]), float(row[f"kd_{j:02d}"])) for j in range(12))
            key = ";".join(f"{p:g}/{d:g}" for p, d in gains)
            result["gains"][key] = result["gains"].get(key, 0) + 1
            if int(row["valid_mask"]) != 4095 or int(row["err_mask"]) or int(row["clamped"]):
                continue
            result["healthy"] += 1
            if not all(p == 25 and abs(d - .8) < 1e-6 for p, d in gains):
                continue
            result["all_axis_pd"] += 1
            if any(float(row[f"{k}_{j:02d}"]) != 0 for k in ("dq_des", "tau_ff") for j in range(12)):
                continue
            result["zero_targets"] += 1
            if all(math.isfinite(float(row[f"{k}_{j:02d}"])) for k in ("q_des", "q", "dq", "tau", "age") for j in range(12)):
                result["finite"] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    logs = ROOT / "imgo2_deploy/logs"
    inventory = []
    for path in sorted(logs.rglob("robot.csv")):
        meta = path.with_name("meta.json")
        if not meta.exists():
            continue
        data = json.loads(meta.read_text())
        if "joints" in data and "rl_real_imgo2" in data.get("args", ""):
            inventory.append(audit(path))
    split = {role: audit(logs / folder / "robot.csv") for role, folder in RUNS.items()}
    assert len({v["sha256"] for v in split.values()}) == len(split)
    assert all(v["timestamp_strict"] and v["finite"] > 0 for v in split.values())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(dict(split=split, inventory=inventory,
                       limitation="age is integer ms; exact axis send/receive/application timestamps and calibrated output torque absent"), f, indent=2)
    for role, v in split.items():
        print(role, v["rows"], v["finite"], v["sha256"][:12])
    print("inventory runs", len(inventory))


if __name__ == "__main__":
    main()
