"""Standard-library check of roll experiment provenance, completeness and failures."""
import argparse
import json
import math
from pathlib import Path

from audit_go8010_kp25 import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main",type=Path,required=True)
    p.add_argument("--supplement",type=Path,required=True)
    p.add_argument("--channel",type=Path,required=True)
    p.add_argument("--plant",type=Path,required=True)
    p.add_argument("--correction",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();summary={};runs=0
    groups=[("main",a.main,44),("supplement",a.supplement,8),("channel",a.channel,8),("plant",a.plant,8)]
    if a.correction:groups.append(("correction",a.correction,16))
    for label,folder,count in groups:
        d=json.loads((folder/"results.json").read_text())
        assert d["inputs_unchanged"] and len(d["runs"])==count
        hashes=d.get("source_sha256",d.get("input_sha256"))
        for path,h in hashes.items():
            if Path(path).name=="diagnose_roll_factors.py":
                assert sha(folder/"diagnose_roll_factors_snapshot.py")==h
            else:assert sha(Path(path))==h,(path,"changed")
        failures=[]
        for key,r in d["runs"].items():
            assert (folder/(key.replace("/","_")+".npz")).is_file()
            if r["failure"]:failures.append(dict(run=key,reason=r["failure"]))
            if label=="main" and key.endswith("/baseline_repeat"):assert r["repeat_bit_identical"]
            for s in r["scores"]:
                if s["valid"]:
                    assert not r["failure"]
                    assert math.isfinite(s["gyro_6_8hz_rms_rads"]) and s["gyro_6_8hz_rms_rads"]>=0
                    assert len(s["qdes_group_6_8hz_rad"])==3
                else:assert r["failure"],"missing score without a failure explanation"
        summary[label]=dict(runs=count,failures=failures)
        runs+=count
    with a.output.open("x") as f:
        json.dump(dict(passed=True,total_executed_runs=runs,final_distinct_runs=68,groups=summary,
                       scope="provenance, explicit failures, score validity; does not identify real hardware causality"),f,indent=2)
    print("PASS",runs,"bounded runs; failed arms retained",summary)


if __name__=="__main__":main()
