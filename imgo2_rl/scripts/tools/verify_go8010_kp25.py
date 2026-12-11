"""Standard-library provenance/loss/paired-result verification, no simulator needed."""
import argparse
import csv
import json
import math
from pathlib import Path

from audit_go8010_kp25 import ROOT, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); checks=[]
    cfg=json.loads((a.weights/"config.json").read_text())
    assert len(set(cfg["sha256"].values()))==4
    for role,path in cfg["paths"].items():
        assert sha(ROOT/path)==cfg["sha256"][role]
    checks.append("four distinct unchanged original runs")
    metrics=json.loads((a.weights/"metrics.json").read_text())
    filters=json.loads((a.weights/"filter_report.json").read_text())
    for name in ("hip","thigh","shank"):
        with (a.weights/f"{name}_loss.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==cfg["epochs"]
        assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for r in rows for k in ("train_mse_nm2","validation_mse_nm2"))
        best=min(rows,key=lambda r:float(r["validation_mse_nm2"]))
        assert int(best["epoch"])==metrics[name]["best_epoch"]
        assert abs(float(best["validation_mse_nm2"])**.5-metrics[name]["validation"]["network"]["rmse_nm"])<1e-6
        assert sha(a.weights/f"{name}.pt")==metrics[name]["sha256"]
        assert (a.weights/f"{name}_best.pth").is_file()
        norm=json.loads((a.weights/f"{name}_normalization.json").read_text())
        assert len(norm["x_mean"])==len(norm["x_std"])==6
        assert all(v>0 and math.isfinite(v) for v in norm["x_std"]+norm["y_std"])
        assert all(filters[r][name]["windows"]>0 for r in cfg["paths"])
    checks.append("80-epoch histories, validation minima, finite normalization, checkpoint hashes")
    replay=json.loads((a.replay/"results.json").read_text())
    assert replay["input_hashes_unchanged"]
    for path,h in replay["protected_sha256"].items():
        assert sha(Path(path))==h
    for case,r in replay["cases"].items():
        assert r["pd_repeat_bit_identical"]
        assert all(s["completed"] and not s["failure"] for s in r["states"].values())
        assert all(s["event_lateness_max_ms"]<=.500001 for s in r["states"].values())
        for arm in ("real","pd","network"):
            m=r["metrics"][arm]
            for k in ("q_6_8hz_rms_rad","dq_6_8hz_rms_rads","q_tracking_rmse_rad"):
                assert len(m[k])==12 and all(math.isfinite(v) and v>=0 for v in m[k])
            for signal in ("q","dq"):
                assert len(r["metrics"]["amplitude_phase"][arm][signal]["phase_to_qdes_deg"])==12
    checks.append("three completed paired cases, bit-identical PD repeats, all-axis metrics and phases")
    assert len(replay["cases"])==3
    with a.output.open("x") as f:
        json.dump(dict(passed=True,checks=checks,limitation="provenance and result contracts; not motor calibration or sim2real validation"),f,indent=2)
    print("PASS",*checks,sep="\n")


if __name__=="__main__":
    main()
