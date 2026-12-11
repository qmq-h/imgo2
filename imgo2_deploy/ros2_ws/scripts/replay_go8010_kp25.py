"""SIMULATION ONLY. Bounded paired PD/network target replay in MuJoCo."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import pandas as pd
from scipy.signal import periodogram
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "imgo2_rl/scripts/tools"))
from audit_go8010_kp25 import RUNS, sha

JOINTS = [f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "shank")]
CASES = {
    "forward": ("test_forward", 22., 36., 30., 35.9),
    "backward1": ("test_backward", 98., 110., 102.7, 109.7),
    # Original 114.5-120s contains a 31.077ms RL feedback gap at 115.606-115.637s.
    # Score the contiguous 116-120s tail, selected only by data quality.
    "backward2": ("test_backward", 110., 120.5, 116., 120.),
}


def roll(q):
    w,x,y,z = np.moveaxis(q,-1,0)
    return np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))


def band(x):
    f,p = periodogram(x,fs=200,axis=0)
    return np.sqrt(p[(f>=6)&(f<=8)].sum(axis=0)*(f[1]-f[0]))


def rms(x):
    return np.sqrt(np.mean(x*x,axis=0))


def simulate(model, initial, target_t, target, nets, mode, limits, duration):
    d=mujoco.MjData(model)
    d.qpos[:]=initial[0]; d.qvel[:]=initial[1]
    mujoco.mj_forward(model,d)
    ja=np.array([model.joint(j).qposadr[0] for j in JOINTS])
    va=np.array([model.joint(j).dofadr[0] for j in JOINTS])
    aa=np.array([model.actuator(j+"_motor").id for j in JOINTS])
    ranges=np.array([model.joint(j).range for j in JOINTS])
    dt=model.opt.timestep; stride=int(round(.005/dt)); hist=int(round(.005/dt))
    assert abs(dt*stride-.005)<1e-12
    q0=np.clip(target[0],ranges[:,0],ranges[:,1])
    errors=[q0-d.qpos[ja]]*(2*hist+1); velocities=[d.qvel[va].copy()]*(2*hist+1)
    rows=[]; saturation=0; ood_count=0; total=0; completed=True; failure=""
    event_steps=np.ceil((target_t-1e-12)/dt).astype(int)
    ci=0
    for step in range(int(round(duration/dt))+1):
        while ci+1<len(event_steps) and event_steps[ci+1]<=step:
            ci+=1
        qdes=np.clip(target[ci],ranges[:,0],ranges[:,1])
        q=d.qpos[ja].copy(); dq=d.qvel[va].copy()
        if step % stride==0:
            # Free-joint angular qvel is in the body frame, like the logged gyro.
            rows.append(np.r_[step*dt,q,dq,roll(d.qpos[3:7]),d.qvel[3],d.qpos[2]])
        e=qdes-q
        errors=[e.copy()]+errors[:-1]; velocities=[dq.copy()]+velocities[:-1]
        x=np.stack([errors[0],errors[hist],errors[2*hist],velocities[0],velocities[hist],velocities[2*hist]],axis=1).astype("float32")
        if mode=="pd":
            effort=25*e-.8*dq
        else:
            effort=np.empty(12)
            with torch.no_grad():
                for kind,net in enumerate(nets):
                    xx=torch.from_numpy(x[kind::3])
                    effort[kind::3]=net(xx).numpy().ravel()
                    ood_count+=int(((xx-net.mean).abs()>5*net.scale).any(dim=1).sum())
                    total+=4
        if not np.isfinite(effort).all() or not np.isfinite(d.qpos).all():
            completed=False; failure="nonfinite dynamics"; break
        saturation+=int((np.abs(effort)>limits).sum())
        d.ctrl[aa]=np.clip(effort,-limits,limits)
        if step==int(round(duration/dt)):
            break
        mujoco.mj_step(model,d)
        if d.time < step*dt or d.qpos[2] < .08 or abs(roll(d.qpos[3:7]))>1.2:
            completed=False; failure=f"fall/instability at {d.time:.6f}s"; break
    return np.array(rows),dict(completed=completed,failure=failure,saturated_axis_steps=saturation,
                               network_5std_ood_fraction=ood_count/max(1,total),
                               min_height_m=float(np.min(np.array(rows)[:,-1])),
                               target_events=len(target_t), event_lateness_max_ms=float(np.max(event_steps*dt-target_t)*1000))


def evaluate(t, real, sim, desired):
    # Columns: q12,dq12,roll,gyro_x,height. No fitted lag applied.
    output={}
    for label,a in (("real",real),)+tuple(sim.items()):
        output[label]=dict(q_tracking_rmse_rad=rms(a[:,:12]-desired).tolist(),
                           q_ac_amplitude_rms_rad=np.std(a[:,:12],axis=0).tolist(),
                           dq_rms_rads=rms(a[:,12:24]).tolist(),
                           q_6_8hz_rms_rad=band(a[:,:12]).tolist(),
                           dq_6_8hz_rms_rads=band(a[:,12:24]).tolist(),
                           roll_rms_rad=float(rms(a[:,24])),roll_std_rad=float(np.std(a[:,24])),
                           gyro_rms_rads=float(rms(a[:,25])),gyro_6_8hz_rms_rads=float(band(a[:,25])))
        if label!="real":
            output[label].update(q_vs_real_rmse_rad=rms(a[:,:12]-real[:,:12]).tolist(),
                                 dq_vs_real_rmse_rads=rms(a[:,12:24]-real[:,12:24]).tolist(),
                                 q_all_axes_rmse_rad=float(rms((a[:,:12]-real[:,:12]).ravel())),
                                 dq_all_axes_rmse_rads=float(rms((a[:,12:24]-real[:,12:24]).ravel())))
    # Hann-window complex amplitude at each joint's strongest target bin in 6-8Hz.
    window=np.hanning(len(t))[:,None]
    freqs=np.fft.rfftfreq(len(t),.005)
    target_fft=np.fft.rfft((desired-desired.mean(0))*window,axis=0)
    inds=np.flatnonzero((freqs>=6)&(freqs<=8))
    pick=inds[np.abs(target_fft[inds]).argmax(axis=0)]
    phase={}
    for label,a in (("real",real),)+tuple(sim.items()):
        phase[label]={}
        for signal,cols in (("q",slice(0,12)),("dq",slice(12,24))):
            spectrum=np.fft.rfft((a[:,cols]-a[:,cols].mean(0))*window,axis=0)
            z=spectrum[pick,np.arange(12)]
            zt=target_fft[pick,np.arange(12)]
            phase[label][signal]=dict(frequency_hz=freqs[pick].tolist(),
                                     amplitude= (2*np.abs(z)/window.sum()).tolist(),
                                     phase_to_qdes_deg=np.rad2deg(np.angle(z*np.conj(zt))).tolist())
    output["amplitude_phase"]=phase
    output["phase_note"]="relative to same logged q_des bin; diagnostic only, no lag optimization, low excitation/coherence can make phase unreliable"
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    a=p.parse_args(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    model_path=ROOT/"imgo2_description/mjcf/scene.xml"
    protected={str(path):sha(path) for path in (model_path, model_path.with_name("imgo2.xml"),
                *(a.weights/f"{name}.pt" for name in ("hip","thigh","shank")))}
    nets=[torch.jit.load(str(a.weights/f"{name}.pt")).eval() for name in ("hip","thigh","shank")]
    model=mujoco.MjModel.from_xml_path(str(model_path))
    assert model.nu==12 and abs(model.opt.timestep-.0005)<1e-12
    meta=dict(mujoco=mujoco.__version__,python=sys.executable,weights=str(a.weights),protected_sha256=protected,
              script_sha256=sha(Path(__file__)),physics_dt_s=float(model.opt.timestep),servo_dt_s=.0005,
              history_s=[0,.005,.010], history_initialization="constant initial simulated e/dq for 10ms",
              target_timing="original host t_mono ZOH, rounded UP to next physics tick; no added/fitted delay",
              feedback_comparison="per-axis host time minus integer age midpoint .5ms, linear resampling offline at 200Hz",
              torque_limit="per-run meta config.torque_limits (command limit; actual motor saturation uncalibrated)",
              initial_limit="base xyz=(0,0,.2941), linear velocity=0 assumed; logged quaternion, q/dq, gyro used. Real base pose/velocity/contact state unavailable",
              engine_limit="new MuJoCo paired harness, not reproduction of old Gazebo ODE or production callback; same .5ms servo for both arms",
              cases={})
    for case in a.cases:
        role,start,end,score0,score1=CASES[case]
        path=ROOT/"imgo2_deploy/logs"/RUNS[role]/"robot.csv"
        protected[str(path)]=sha(path)
        d=pd.read_csv(path); ts=d.t_mono_ms.to_numpy()*.001
        c=lambda k:d[[f"{k}_{i:02d}" for i in range(12)]].to_numpy()
        first=np.searchsorted(ts,start,side="right")-1
        ids=np.r_[first,np.flatnonzero((ts>start)&(ts<=end))]
        assert len(ids)>2 and ts[ids[-1]]>end-.01
        assert np.all(d["mode"].to_numpy()[ids]==3)
        assert np.all(d.valid_mask.to_numpy()[ids]==4095) and np.all(d.err_mask.to_numpy()[ids]==0)
        assert np.all(d.clamped.to_numpy()[ids]==0)
        assert np.all(c("kp")[ids]==25) and np.allclose(c("kd")[ids],.8)
        assert np.all(c("dq_des")[ids]==0) and np.all(c("tau_ff")[ids]==0)
        target_t=np.maximum(0,ts[ids]-start); target=c("q_des")[ids]
        initial_q=np.zeros(model.nq); initial_v=np.zeros(model.nv)
        quat=d[["quat_w","quat_x","quat_y","quat_z"]].to_numpy()[first]
        initial_q[:7]=np.r_[0,0,.2941,quat/np.linalg.norm(quat)]
        for i,j in enumerate(JOINTS):
            initial_q[model.joint(j).qposadr[0]]=c("q")[first,i]
            initial_v[model.joint(j).dofadr[0]]=c("dq")[first,i]
        initial_v[3:6]=d[["gyro_x","gyro_y","gyro_z"]].to_numpy()[first]
        runmeta=json.loads(path.with_name("meta.json").read_text())
        limits=np.asarray(runmeta["config"]["torque_limits"])
        assert np.all(limits>0) and np.all(limits<=model.actuator_ctrlrange[:,1])
        traces={}; states={}
        for mode in ("pd","network","pd_repeat"):
            trace,state=simulate(model,(initial_q,initial_v),target_t,target,nets,
                                 "pd" if mode=="pd_repeat" else mode,limits,end-start)
            traces[mode]=trace; states[mode]=state
            np.savez_compressed(out/f"{case}_{mode}.npz",trace=trace,target_t=target_t,target=target,
                                initial_q=initial_q,initial_v=initial_v,limits=limits)
            print(case,mode,state,flush=True)
        assert np.array_equal(traces["pd"],traces["pd_repeat"])
        result=dict(source=str(path.relative_to(ROOT)),source_sha256=sha(path),start_s=start,end_s=end,
                    score_s=[score0,score1],limits_nm=limits.tolist(),states=states,pd_repeat_bit_identical=True)
        if case=="backward2":
            result["score_window_limit"]="Original 114.5-120s has a 31.077ms RL feedback gap at 115.606-115.637s; report contiguous 116-120s only. Full simulation still 110-120.5s."
        if all(v["completed"] for v in states.values()):
            grid=np.arange(score0,score1-1e-9,.005)
            real=np.zeros((len(grid),27))
            timing={}
            for i in range(12):
                rx=ts-c("age")[:,i]*.001-.0005
                # Select local valid measurements then discard nonadvancing proxies.
                ix=np.flatnonzero((ts>score0-.03)&(ts<score1+.03)&(c("age")[:,i]>=0)&(c("age")[:,i]<=5))
                ix=ix[np.r_[True,rx[ix[1:]]>np.maximum.accumulate(rx[ix[:-1]])]]
                if len(ix)<2 or np.max(np.diff(rx[ix]))>.02 or rx[ix[0]]>grid[0] or rx[ix[-1]]<grid[-1]:
                    raise ValueError("insufficient monotonic feedback coverage")
                timing[str(i)]=dict(age_ms_p95=float(np.percentile(c("age")[ix,i],95)),max_rx_gap_ms=float(np.max(np.diff(rx[ix]))*1000))
                real[:,i]=np.interp(grid,rx[ix],c("q")[ix,i])
                real[:,12+i]=np.interp(grid,rx[ix],c("dq")[ix,i])
            iq=d[["quat_w","quat_x","quat_y","quat_z"]].to_numpy()
            body_rx=ts-d.imu_age_ms.to_numpy()*.001-.0005
            ix=np.flatnonzero((ts>score0-.03)&(ts<score1+.03)&(d.imu_valid.to_numpy()==1)
                             &(d.imu_age_ms.to_numpy()>=0)&(d.imu_age_ms.to_numpy()<=10))
            ix=ix[np.r_[True,body_rx[ix[1:]]>np.maximum.accumulate(body_rx[ix[:-1]])]]
            if len(ix)<2 or np.max(np.diff(body_rx[ix]))>.025 or body_rx[ix[0]]>grid[0] or body_rx[ix[-1]]<grid[-1]:
                raise ValueError("insufficient IMU coverage")
            timing["imu"]=dict(max_rx_gap_ms=float(np.max(np.diff(body_rx[ix]))*1000),
                                age_ms_p95=float(np.percentile(d.imu_age_ms.to_numpy()[ix],95)),
                                permitted_interpolation_gap_ms=25)
            real[:,24]=np.interp(grid,body_rx[ix],roll(iq[ix]))
            real[:,25]=np.interp(grid,body_rx[ix],d.gyro_x.to_numpy()[ix])
            real[:,26]=np.nan
            desired=target[np.clip(np.searchsorted(target_t,grid-start,side="right")-1,0,len(target)-1)]
            sims={mode:np.stack([np.interp(grid-start,tr[:,0],tr[:,k]) for k in range(1,28)],axis=1)
                  for mode,tr in traces.items() if mode!="pd_repeat"}
            result["metrics"]=evaluate(grid,real,sims,desired); result["feedback_timing"]=timing
            np.savez_compressed(out/f"{case}_aligned.npz",time_s=grid,real=real,pd=sims["pd"],
                                network=sims["network"],qdes=desired)
            for mode in sims:
                print(case,mode,"q RMSE",result["metrics"][mode]["q_all_axes_rmse_rad"],
                      "dq RMSE",result["metrics"][mode]["dq_all_axes_rmse_rads"],flush=True)
        else:
            result["metrics_status"]="Incomplete arm; no full-window paired metrics claimed"
        meta["cases"][case]=result
        (out/"results.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    assert all(sha(Path(k))==v for k,v in protected.items())
    meta["input_hashes_unchanged"]=True
    (out/"results.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
