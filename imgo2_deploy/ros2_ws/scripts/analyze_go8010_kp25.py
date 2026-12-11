"""Plot frozen offline training and paired replay; export all-joint metrics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train_go8010_kp25 import ROOT, RUNS, load_samples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--prefix",type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(1)
    out=a.prefix
    if Path(str(out)+"_summary.png").exists():
        raise FileExistsError("Use a new analysis prefix")
    fig,axes=plt.subplots(1,3,figsize=(12,3.2),layout="constrained")
    for ax,name in zip(axes,("hip","thigh","shank")):
        data=pd.read_csv(a.weights/f"{name}_loss.csv")
        for key,label in (("train_mse_nm2","Train"),("validation_mse_nm2","Validation")):
            ax.semilogy(data.epoch,np.sqrt(data[key]),label=label)
        ax.set(title=name,xlabel="Epoch",ylabel="Torque RMSE (Nm)");ax.grid(alpha=.2);ax.legend()
    fig.savefig(str(out)+"_loss.png",dpi=170);plt.close(fig)
    results=json.loads((a.replay/"results.json").read_text())
    fig,axes=plt.subplots(3,3,figsize=(15,9),layout="constrained")
    colors={"real":"black","pd":"#3274a1","network":"#e1812c"}
    rows=[]
    names=[f"{leg}.{kind}" for leg in ("FL","FR","RL","RR") for kind in ("H","T","S")]
    for row,(case,r) in enumerate(results["cases"].items()):
        d=np.load(a.replay/f"{case}_aligned.npz")
        for label in colors:
            axes[row,0].plot(d["time_s"],d[label][:,25],color=colors[label],lw=.8,label=label)
        axes[row,0].set(title=f"{case}: body gyro X",ylabel="rad/s",xlabel="Log time (s)")
        x=np.arange(12)
        for col,(key,title) in enumerate((("q_vs_real_rmse_rad","q error vs real (rad)"),
                                        ("dq_vs_real_rmse_rads","dq error vs real (rad/s)")),1):
            for shift,label in ((-.19,"pd"),(.19,"network")):
                axes[row,col].bar(x+shift,r["metrics"][label][key],width=.38,color=colors[label],label=label)
            axes[row,col].set(title=title,xticks=x,xticklabels=names)
            axes[row,col].tick_params(axis="x",rotation=60)
        for label in colors:
            m=r["metrics"][label]; ph=r["metrics"]["amplitude_phase"][label]
            for i,name in enumerate(names):
                item=dict(case=case,model=label,joint=name)
                for key in ("q_tracking_rmse_rad","q_ac_amplitude_rms_rad","dq_rms_rads",
                            "q_6_8hz_rms_rad","dq_6_8hz_rms_rads","q_vs_real_rmse_rad","dq_vs_real_rmse_rads"):
                    item[key]=m[key][i] if key in m else 0.
                for signal in ("q","dq"):
                    for key in ("frequency_hz","amplitude","phase_to_qdes_deg"):
                        item[signal+"_"+key]=ph[signal][key][i]
                rows.append(item)
        # Full twelve-axis trajectory panels, kept with the raw replay output.
        for signal,offset,unit in (("q",0,"rad"),("dq",12,"rad/s")):
            f,aa=plt.subplots(4,3,figsize=(14,9),sharex=True,layout="constrained")
            for i,ax in enumerate(aa.ravel()):
                for label in colors:
                    ax.plot(d["time_s"],d[label][:,i+offset],lw=.8,color=colors[label],label=label)
                if signal=="q": ax.plot(d["time_s"],d["qdes"][:,i],color="gray",alpha=.6,lw=.6,label="q_des")
                ax.set(title=names[i],ylabel=unit);ax.grid(alpha=.2)
            aa[0,0].legend(fontsize=7,ncol=2)
            f.suptitle(f"{case} : {signal}, same recorded targets, no phase adjustment")
            f.savefig(a.replay/f"{case}_{signal}.png",dpi=140);plt.close(f)
    for ax in axes.ravel(): ax.grid(alpha=.2,axis="y")
    axes[0,0].legend(ncol=3,fontsize=8);axes[0,1].legend(fontsize=8)
    fig.suptitle("Held-out same-target replay: torque prediction gain does not ensure motion gain")
    fig.savefig(str(out)+"_summary.png",dpi=170);plt.close(fig)
    with Path(str(out)+"_joints.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Frozen-network sensitivity to the integer-ms age-bin approximation.
    sensitivity={}
    for role in ("validation","test_backward","test_forward"):
        path=ROOT/"imgo2_deploy/logs"/RUNS[role]/"robot.csv"
        sensitivity[role]={}
        for midpoint in (.1,.5,.9):
            data,filters=load_samples(path,midpoint)
            sensitivity[role][str(midpoint)]={}
            for name,(x,y,idx) in data.items():
                net=torch.jit.load(str(a.weights/f"{name}.pt"))
                with torch.no_grad():
                    network=(net(x)-y).square().mean().sqrt().item()
                    pd_error=(25*x[:,:1]-.8*x[:,3:4]-y).square().mean().sqrt().item()
                sensitivity[role][str(midpoint)][name]=dict(windows=len(x),network_rmse_nm=network,pd_rmse_nm=pd_error)
    Path(str(out)+"_timing_sensitivity.json").write_text(json.dumps(sensitivity,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    main()
