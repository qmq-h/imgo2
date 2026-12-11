"""Summarize controlled roll experiments without turning sensitivity into causality."""
import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnose_roll_factors import SOURCE,SEGMENTS,band,grouped,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main",type=Path,required=True)
    p.add_argument("--supplement",type=Path,nargs="+")
    p.add_argument("--plant",type=Path,required=True)
    p.add_argument("--correction",type=Path)
    p.add_argument("--prefix",type=Path,required=True)
    a=p.parse_args();prefix=str(a.prefix)
    runs=json.loads((a.main/"results.json").read_text())
    archives={"main":copy.deepcopy(runs)}
    for index,folder in enumerate(a.supplement or []):
        supplement=json.loads((folder/"results.json").read_text());archives[f"supplement_{index}"]=supplement
        for k,v in supplement["runs"].items():
            assert k not in runs["runs"];runs["runs"][k]=v
    plant=json.loads((a.plant/"results.json").read_text());archives["plant"]=plant
    if a.correction:
        corrected=json.loads((a.correction/"results.json").read_text());archives["correction"]=corrected
        archives["superseded_run_keys"]=list(corrected["runs"])
        for k,v in corrected["runs"].items():
            assert k in runs["runs"];runs["runs"][k]=v
    archives["effective_closed_loop_runs"]=copy.deepcopy(runs["runs"])
    archives["analysis_source_sha256"]=sha(Path(__file__))
    robot=pd.read_csv(SOURCE/"robot.csv");rt=robot.t_mono_ms.to_numpy()/1000
    real={}
    for segment,(start,end,windows) in SEGMENTS.items():
        for lo,hi in windows:
            grid=np.arange(lo,hi-1e-9,.005)
            gyro=np.interp(grid,rt,robot.gyro_x)
            target=robot[[f"q_des_{i:02}" for i in range(12)]].to_numpy()[np.searchsorted(rt,grid,side="right")-1]
            rollq=robot[["quat_w","quat_x","quat_y","quat_z"]].to_numpy()
            roll=np.arctan2(2*(rollq[:,0]*rollq[:,1]+rollq[:,2]*rollq[:,3]),1-2*(rollq[:,1]**2+rollq[:,2]**2))
            real[f"{segment}/{lo}"]=dict(gyro_6_8hz_rms_rads=float(band(gyro)),
                                        gyro_rms_rads=float(np.sqrt(np.mean(gyro**2))),
                                        qdes_group_6_8hz_rad=grouped(band(target)),roll_std_deg=float(np.std(np.interp(grid,rt,roll))*180/np.pi))
    archives["real_reference"]=real
    rows=[]
    for kind,data in (("closed_loop",runs),("fixed_targets",plant)):
        for key,r in data["runs"].items():
            for s in r["scores"]:
                row=dict(kind=kind,run=key,start_s=s["span_s"][0],end_s=s["span_s"][1],valid=s["valid"],failure=r["failure"])
                for metric in ("gyro_6_8hz_rms_rads","gyro_rms_rads","roll_std_deg","mean_vx","q_vs_real_rmse_rad","dq_vs_real_rmse_rads"):
                    row[metric]=s.get(metric,"")
                row["hip_qdes_6_8hz_rad"]=s.get("qdes_group_6_8hz_rad",[""])[0]
                rows.append(row)
    with Path(prefix+"_metrics.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    # A single figure distinguishes measured inputs from hypothetical delay tests.
    labels=["baseline","actuator_net","imu_delay_10","imu_delay_20","motor_delay_20",
            "logged_pipeline","net_logged_pipeline","net_pipeline_imu_10",
            "torque_lag_10","kp_lower","kd_higher","pd_new","real_gyro","real_gravity","real_imu"]
    windows=[("forward",0),("backward",0),("backward",1)]
    fig,axes=plt.subplots(3,2,figsize=(14,14),layout="constrained")
    for row,(segment,wi) in enumerate(windows):
        lo,hi=SEGMENTS[segment][2][wi];truth=real[f"{segment}/{lo}"]
        for col,metric in enumerate(("gyro_6_8hz_rms_rads","qdes_group_6_8hz_rad")):
            ax=axes[row,col];y=np.arange(len(labels));values=[];valid=[]
            for name in labels:
                r=runs["runs"].get(f"{segment}/{name}")
                s=r["scores"][wi] if r else {"valid":False}
                v=s.get(metric,np.nan);values.append(v[0] if isinstance(v,list) else v);valid.append(s["valid"])
            colors=["#e1812c" if n.startswith("real_") else "#3274a1" for n in labels]
            ax.barh(y,values,color=colors)
            reference=truth[metric][0] if col else truth[metric]
            ax.axvline(reference,color="black",ls="--",lw=1,label="Hardware reference")
            ax.set(yticks=y,yticklabels=labels,title=f"{segment} {lo:g}-{hi:g}s",xlabel="Gyro X 6-8Hz RMS (rad/s)" if col==0 else "Hip target 6-8Hz RMS (rad)")
            ax.invert_yaxis();ax.grid(alpha=.2,axis="x")
            for i,ok in enumerate(valid):
                if not ok:ax.text(0,i,"FELL / unavailable",fontsize=8,color="red")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Blue: self-feedback simulation; orange: exogenous real-IMU forcing; dashed: hardware")
    fig.savefig(prefix+"_closed_loop.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    names=["baseline","kp_lower","kd_higher","both"]
    for ax,(segment,wi) in zip(axes,windows):
        lo,hi=SEGMENTS[segment][2][wi];values=[]
        for name in names:
            s=plant["runs"][f"{segment}/{name}"]["scores"][wi]
            values.append(s.get("gyro_6_8hz_rms_rads",np.nan))
        ax.bar(names,values,color=["#3274a1","#55a868","#c44e52","#8172b3"])
        ax.set_xlim(-.6,3.6);ax.set_xticks(range(4),names)
        ax.tick_params(axis="x",rotation=25);ax.set(title=f"{segment} {lo:g}-{hi:g}s",ylabel="Gyro X 6-8Hz RMS (rad/s)")
        for i,v in enumerate(values):
            if not np.isfinite(v):ax.text(i,0,"FELL",ha="center",color="red")
        ax.grid(alpha=.2,axis="y")
    fig.suptitle("Same recorded targets, no actor: lower stiffness and higher damping tested separately")
    fig.savefig(prefix+"_pd_replay.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout="constrained")
    for ax,(key,w) in zip(axes,runs["offline"]["windows"].items()):
        names=[k for k in w["ablations"] if k!="base"]
        values=[100*w["ablations"][k]["hip_reduction_fraction"] for k in names]
        ax.bar(names,values,color="#3274a1");ax.tick_params(axis="x",rotation=45)
        ax.set(title=key,ylabel="Hip target band RMS reduction (%)");ax.axhline(0,color="gray",lw=.6)
    fig.suptitle("Offline one-step sensitivity: noncausal input-band removal, not an online filter")
    fig.savefig(prefix+"_ablation.png",dpi=160);plt.close(fig)
    from scipy.signal import welch
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
    for col,(segment,wi) in enumerate(windows):
        lo,hi=SEGMENTS[segment][2][wi];grid=np.arange(lo,hi-1e-9,.005)
        realgyro=np.interp(grid,rt,robot.gyro_x)
        realtarget=robot[[f"q_des_{i:02}" for i in range(12)]].to_numpy()[np.searchsorted(rt,grid,side="right")-1]
        data={"hardware":(realgyro,realtarget[:,::3])}
        for label in ("baseline","actuator_net","net_pipeline_imu_10","net_pipeline_gyro_10"):
            folders=([a.correction] if a.correction else [])+[a.main]+(a.supplement or [])
            folder=next(d for d in folders if (d/f"{segment}_{label}.npz").exists())
            tr=np.load(folder/f"{segment}_{label}.npz")["trace"]
            selected=(tr[:,0]>=lo-SEGMENTS[segment][0]-1e-9)&(tr[:,0]<hi-SEGMENTS[segment][0]-1e-9)
            tr=tr[selected];data[label]=(tr[:,5],tr[:,35:47:3])
        for label,(gyro,hips) in data.items():
            for row,values in enumerate((gyro,hips)):
                f,power=welch(values,fs=200,nperseg=min(400,len(values)),axis=0)
                if row:power=power.mean(axis=1)
                keep=(f>=.5)&(f<=15)
                axes[row,col].semilogy(f[keep],power[keep],lw=1,label=label)
                axes[row,col].axvspan(6,8,alpha=.03,color="gray")
                axes[row,col].set(title=f"{segment} {lo:g}-{hi:g}s",xlabel="Hz",ylabel="Gyro PSD" if row==0 else "Hip target PSD")
                axes[row,col].grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle("Own-feedback combined cases: frequency comparison, no phase alignment")
    fig.savefig(prefix+"_spectra.png",dpi=160);plt.close(fig)
    # Save source archives separately from the merged lookup to preserve provenance.
    with Path(prefix+"_results.json").open("x") as f:json.dump(archives,f,indent=2)
    print(len(runs["runs"]),"closed-loop runs",len(plant["runs"]),"fixed-target runs")


if __name__=="__main__":main()
