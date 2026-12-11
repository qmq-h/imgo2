"""SIMULATION ONLY: PD gain ablation with identical prerecorded targets, no actor."""
import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import torch

from diagnose_roll_factors import ROOT,SOURCE,POLICY,JOINTS,SEGMENTS,Harness,sha,band,grouped,rpy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cfg=json.loads((SOURCE/"meta.json").read_text())["config"]
    h=Harness(torch.jit.load(str(POLICY)).eval(),[],cfg);initial=h.warmup()[0]
    robot=pd.read_csv(SOURCE/"robot.csv");time=robot.t_mono_ms.to_numpy()/1000
    targets=robot[[f"q_des_{i:02}" for i in range(12)]].to_numpy()
    files=[SOURCE/"robot.csv",SOURCE/"meta.json",POLICY,Path(__file__),
           ROOT/"imgo2_deploy/ros2_ws/scripts/diagnose_roll_factors.py",
           ROOT/"imgo2_description/mjcf/scene.xml",ROOT/"imgo2_description/mjcf/imgo2.xml"]
    hashes={str(f):sha(f) for f in files}
    result=dict(input_sha256=hashes,mode="same prerecorded q_des, no actor during replay; common warm-up state; original host timestamps ZOH",runs={})
    gains=dict(baseline=(np.full(12,25.),np.full(12,.8)),
               kp_lower=(np.tile([20.,23.,23.],4),np.full(12,.8)),
               kd_higher=(np.full(12,25.),np.tile([1.6,1.4,1.4],4)),
               both=(np.tile([20.,23.,23.],4),np.tile([1.6,1.4,1.4],4)))
    for segment,(start,end,windows) in SEGMENTS.items():
        ids=np.flatnonzero((time>=start-.01)&(time<=end+.01))
        assert np.all(robot["mode"].to_numpy()[ids]==3) and np.all(robot.clamped.to_numpy()[ids]==0)
        assert np.allclose(robot[[f"kp_{i:02}" for i in range(12)]].to_numpy()[ids],25)
        assert np.allclose(robot[[f"kd_{i:02}" for i in range(12)]].to_numpy()[ids],.8)
        for name,(kp,kd) in gains.items():
            d=copy.copy(initial);trace=[];failure=""
            for step in range(round((end-start)/h.dt)+1):
                t=step*h.dt;idx=max(0,np.searchsorted(time,start+t,side="right")-1)
                target=targets[idx];q=d.qpos[h.qadr].copy();dq=d.qvel[h.vadr].copy()
                effort=kp*(np.clip(target,h.ranges[:,0],h.ranges[:,1])-q)-kd*dq
                d.ctrl[h.aa]=np.clip(effort,-h.limits,h.limits)
                d.xfrc_applied[h.base,3]=.2 if 4<=t<4.05 else 0
                if step%10==0:trace.append(np.r_[t,d.qpos[2],rpy(d.qpos[3:7])[0],d.qvel[3],q,dq,target])
                if d.qpos[2]<.12 or abs(rpy(d.qpos[3:7])[0])>1.05:
                    failure=f"fall at {t:.4f}";break
                if t<end-start-1e-9:mujoco.mj_step(h.m,d)
            tr=np.array(trace);scores=[]
            for lo,hi in windows:
                v=tr[(tr[:,0]>=lo-start-1e-9)&(tr[:,0]<hi-start-1e-9)]
                if failure:
                    scores.append(dict(span_s=[lo,hi],valid=False));continue
                grid=start+v[:,0]
                qr=np.stack([np.interp(grid,time,robot[f"q_{i:02}"]) for i in range(12)],axis=1)
                dqr=np.stack([np.interp(grid,time,robot[f"dq_{i:02}"]) for i in range(12)],axis=1)
                scores.append(dict(span_s=[lo,hi],valid=True,gyro_6_8hz_rms_rads=float(band(v[:,3])),
                                   gyro_rms_rads=float(np.sqrt(np.mean(v[:,3]**2))),roll_std_deg=float(np.std(v[:,2])*180/np.pi),
                                   qdes_group_6_8hz_rad=grouped(band(v[:,28:40])),
                                   q_vs_real_rmse_rad=float(np.sqrt(np.mean((v[:,4:16]-qr)**2))),
                                   dq_vs_real_rmse_rads=float(np.sqrt(np.mean((v[:,16:28]-dqr)**2)))))
            np.savez_compressed(out/f"{segment}_{name}.npz",trace=tr)
            result["runs"][f"{segment}/{name}"]=dict(kp=kp.tolist(),kd=kd.tolist(),failure=failure,scores=scores)
            (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
            print(segment,name,failure or [round(s["gyro_6_8hz_rms_rads"],3) for s in scores],flush=True)
    assert all(sha(Path(f))==v for f,v in hashes.items())
    result["inputs_unchanged"]=True;(out/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
