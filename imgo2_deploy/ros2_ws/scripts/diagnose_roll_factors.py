"""SIMULATION ONLY: frozen policy sensitivity and controlled closed-loop roll tests."""
import argparse
import copy
import heapq
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, periodogram
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"imgo2_rl/scripts/tools"))
from audit_go8010_kp25 import sha

SOURCE=ROOT/"imgo2_deploy/logs/nov22_174106_unassisted/source/2026-11-22_17-41-06_5160"
POLICY=ROOT/"imgo2_deploy/logs/ppo_nov22_review/intermediate/nov22_7000.pt"
WEIGHTS=ROOT/"imgo2_deploy/logs/go8010_kp25_20261211"
JOINTS=[f"{leg}_{part}_joint" for leg in ("FL","FR","RL","RR") for part in ("hip","thigh","shank")]
SEGMENTS={"forward":(64.,79.,[(71.55,77.10)]),"backward":(95.,121.,[(102.7,109.7),(116.,120.)])}
CASES={
    "baseline":{},"baseline_repeat":{},"no_pulse":{"pulse":False},
    "actuator_net":{"actuator":"network"},
    **{f"imu_delay_{ms}":dict(imu_delay_ms=ms) for ms in (5,10,20)},
    **{f"motor_delay_{ms}":dict(motor_delay_ms=ms) for ms in (5,10,20)},
    "net_imu_delay_10":dict(actuator="network",imu_delay_ms=10),
    "net_motor_delay_10":dict(actuator="network",motor_delay_ms=10),
    "capture_jitter_only":dict(timing="logged_capture"),
    "logged_pipeline":dict(timing="logged_pipeline"),
    "pipeline_fixed_5_5":dict(timing="fixed_pipeline",pipeline_ms=5.5),
    "torque_lag_10":dict(torque_lag_ms=10),
    "kp_lower":dict(gain="kp_lower"),"kd_higher":dict(gain="kd_higher"),
    "pd_new":dict(gain="both"),
    "real_gyro":dict(inject="gyro"),"real_gravity":dict(inject="gravity"),
    "real_imu":dict(inject="imu"),
    "net_logged_pipeline":dict(actuator="network",timing="logged_pipeline"),
    "net_pipeline_imu_5":dict(actuator="network",timing="logged_pipeline",imu_delay_ms=5),
    "net_pipeline_imu_10":dict(actuator="network",timing="logged_pipeline",imu_delay_ms=10),
    "net_imu_delay_20":dict(actuator="network",imu_delay_ms=20),
    "net_pipeline_gyro_10":dict(actuator="network",timing="logged_pipeline",gyro_delay_ms=10),
    "net_pipeline_gravity_10":dict(actuator="network",timing="logged_pipeline",gravity_delay_ms=10),
    "net_pipeline_imu_10_no_pulse":dict(actuator="network",timing="logged_pipeline",imu_delay_ms=10,pulse=False),
    "net_pipeline_imu_5_no_pulse":dict(actuator="network",timing="logged_pipeline",imu_delay_ms=5,pulse=False),
}


def band(x,fs=200):
    f,p=periodogram(x,fs=fs,axis=0)
    return np.sqrt(p[(f>=6)&(f<=8)].sum(axis=0)*(f[1]-f[0]))


def grouped(x):
    return np.sqrt(np.mean(np.asarray(x).reshape(4,3)**2,axis=0)).tolist()


def hold(t,x,g):
    return x[np.maximum(0,np.searchsorted(t,g,side="right")-1)]


def rpy(q):
    w,x,y,z=q
    return np.array([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x),-1,1)),
                     np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))])


def make_schedule(policy_df,start,end,dt,mode="uniform",pipeline_ms=0):
    captures=policy_df.input_captured_ms.to_numpy()*.001
    submit=policy_df.t_mono_ms.to_numpy()*.001
    ids=np.flatnonzero((captures>=start)&(captures<end))
    if mode in ("logged_capture","logged_pipeline"):
        cap=captures[ids]-start
        apply=submit[ids]-start if mode=="logged_pipeline" else cap.copy()
    else:
        cap=np.arange(int(np.ceil((end-start-1e-10)/.02)))*.02
        apply=cap+pipeline_ms*.001
    c=np.ceil((cap-1e-10)/dt).astype(int);a=np.ceil((apply-1e-10)/dt).astype(int)
    assert np.all(np.diff(c)>0) and np.all(a>=c)
    # Logged consume times must not reorder policy results.
    assert np.all(np.diff(a)>0)
    return c,a


def offline(policy,df,robot,cfg,out):
    t=df.input_captured_ms.to_numpy()*.001
    obs=df[[f"obs_{i:02}" for i in range(45)]].to_numpy().astype("float32")
    acts=df[[f"act_{i:02}" for i in range(12)]].to_numpy()
    take=(t>=36.9)&(t<318)
    with torch.inference_mode():exact=policy(torch.from_numpy(obs[take])).clamp(-3,3).numpy()
    error=float(np.max(np.abs(exact-acts[take])))
    assert error<3e-5
    # Match actual host adoption to exact robot tick/gen, then check action mapping.
    joined=df.merge(robot,on=["gen","tick"],suffixes=("_policy","_robot"),validate="one_to_one")
    assert len(joined)==len(df)
    actual=joined[[f"q_des_{i:02}" for i in range(12)]].to_numpy()
    expected=joined[[f"act_{i:02}_policy" for i in range(12)]].to_numpy()*np.array(cfg["action_scale"])+np.array(cfg["default_pose"])
    stable=(joined.t_mono_ms_robot.to_numpy()/1000<318)&(joined.t_mono_ms_robot.to_numpy()/1000>=36.9)
    mapping_error=float(np.max(abs(actual[stable]-expected[stable])))
    assert mapping_error<1e-5
    delays=(joined.t_mono_ms_robot-joined.input_captured_ms).to_numpy()[stable]
    result=dict(exact_action_max_error=error,adopted_target_max_error_rad=mapping_error,
                capture_to_host_ms_percentiles=np.percentile(delays,[0,5,50,95,100]).tolist(),windows={})
    groups=dict(gyro_x=[0],gyro=list(range(3)),gravity=list(range(3,6)),
                joint_q=list(range(9,21)),joint_dq=list(range(21,33)),last_action=list(range(33,45)),imu=list(range(6)))
    sos=butter(3,[6,8],btype="bandstop",fs=50,output="sos")
    for segment,(start,end,windows) in SEGMENTS.items():
        grid=np.arange(start,end,.02)
        x=np.stack([np.interp(grid,t,obs[:,i]) for i in range(45)],axis=1).astype("float32")
        with torch.inference_mode():base=policy(torch.from_numpy(x)).clamp(-3,3).numpy()*cfg["action_scale"]
        outputs={"base":base}
        for name,columns in groups.items():
            changed=x.copy();changed[:,columns]=sosfiltfilt(sos,x[:,columns],axis=0).astype("float32")
            with torch.inference_mode():outputs[name]=policy(torch.from_numpy(changed)).clamp(-3,3).numpy()*cfg["action_scale"]
        for lo,hi in windows:
            use=(grid>=lo)&(grid<hi)
            base_band=grouped(band(base[use],50))
            rows={}
            for name,values in outputs.items():
                b=grouped(band(values[use],50))
                rows[name]=dict(target_6_8hz_group_rms_rad=b,hip_reduction_fraction=1-b[0]/base_band[0],
                                waveform_change_rms_rad=grouped(np.sqrt(np.mean((values[use]-base[use])**2,axis=0))))
            result["windows"][f"{segment}_{lo}"]=dict(start_s=lo,end_s=hi,ablations=rows)
        np.savez_compressed(out/f"{segment}_offline_ablation.npz",time=grid,**outputs)
    return result


class Harness:
    def __init__(self,policy,nets,cfg):
        self.policy=policy;self.nets=nets;self.cfg=cfg
        self.m=mujoco.MjModel.from_xml_path(str(ROOT/"imgo2_description/mjcf/scene.xml"))
        self.dt=float(self.m.opt.timestep);assert abs(self.dt-.0005)<1e-12
        self.qadr=np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.vadr=np.array([self.m.joint(j).dofadr[0] for j in JOINTS])
        self.aa=np.array([self.m.actuator(j+"_motor").id for j in JOINTS])
        self.q0=np.array(cfg["default_pose"]);self.scale=np.array(cfg["action_scale"])
        self.limits=np.array(cfg["torque_limits"])
        self.ranges=np.array([self.m.joint(j).range for j in JOINTS])
        self.base=self.m.body("base").id

    def state(self,d):
        inv=np.r_[d.qpos[3],-d.qpos[4:7]]
        g=np.empty(3);mujoco.mju_rotVecQuat(g,np.array([0.,0.,-1.]),inv)
        return np.r_[d.qvel[3:6],g,d.qpos[self.qadr],d.qvel[self.vadr]]

    def infer(self,imu,motors,command,last,inject=None):
        obs=np.r_[imu[:3]*.25,imu[3:6],command,motors[6:18]-self.q0,motors[18:30]*.05,last].astype("float32")
        if inject is not None:
            group,values=inject
            if group in ("gyro","imu"):obs[:3]=values[:3]
            if group in ("gravity","imu"):obs[3:6]=values[3:6]
        with torch.inference_mode():act=self.policy(torch.from_numpy(obs.clip(-100,100)[None])).numpy().ravel().clip(-3,3)
        return act,self.q0+self.scale*act,obs

    def warmup(self):
        d=mujoco.MjData(self.m);d.qpos[self.qadr]=self.q0
        mujoco.mj_forward(self.m,d)
        footgeoms=[g for g in range(self.m.ngeom) if self.m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE and self.m.geom_bodyid[g] in [self.m.body(f"{leg}_FOOT").id for leg in ("FL","FR","RL","RR")]]
        bottom=min(d.geom_xpos[g,2]-self.m.geom_size[g,0] for g in footgeoms)
        d.qpos[2]+=.005-bottom;mujoco.mj_forward(self.m,d)
        target=self.q0.copy();last=np.zeros(12)
        history=[];errors=[];vels=[]
        for step in range(10000):
            st=self.state(d)
            if step>=4000 and step%40==0:last,target,_=self.infer(st,st,np.zeros(3),last)
            kp,kd=(60,2) if step<4000 else (25,.8)
            e=np.clip(target,self.ranges[:,0],self.ranges[:,1])-d.qpos[self.qadr]
            dq=d.qvel[self.vadr]
            history.append(st);errors.append(e.copy());vels.append(dq.copy())
            d.ctrl[self.aa]=np.clip(kp*e-kd*dq,-self.limits,self.limits)
            mujoco.mj_step(self.m,d)
        assert d.qpos[2]>.15 and np.max(abs(rpy(d.qpos[3:7])[:2]))<.5
        return d,last,target,np.array(history[-200:]),np.array(errors[-21:]),np.array(vels[-21:])

    def run(self,initial,df,segment,options):
        start,end,windows=SEGMENTS[segment]
        d,last,target,prevhistory,preverrors,prevvels=initial
        d=copy.copy(d);last=last.copy();target=target.copy()
        nsteps=round((end-start)/self.dt)
        states=np.zeros((nsteps+201,30));states[:200]=prevhistory
        errors=np.zeros((nsteps+22,12));errors[:21]=preverrors
        vels=np.zeros_like(errors);vels[:21]=prevvels
        mode=options.get("timing","uniform")
        captures,applies=make_schedule(df,start,end,self.dt,mode,options.get("pipeline_ms",0))
        pt=df.input_captured_ms.to_numpy()*.001
        po=df[[f"obs_{i:02}" for i in range(45)]].to_numpy()
        profile_rows=np.maximum(0,np.searchsorted(pt,start+captures*self.dt,side="right")-1)
        commands=po[profile_rows,6:9];realimu=po[profile_rows,:6]
        qi=0;queue=[];trace=[];actors=[];failure="";saturated=0;ood=0;total=0
        kp=np.full(12,25.);kd=np.full(12,.8)
        gain=options.get("gain","")
        if gain in ("kp_lower","both"):kp=np.tile([20.,23.,23.],4)
        if gain in ("kd_higher","both"):kd=np.tile([1.6,1.4,1.4],4)
        filtered=np.clip(25*errors[20]-.8*vels[20],-self.limits,self.limits)
        for step in range(nsteps+1):
            t=step*self.dt;st=self.state(d);states[200+step]=st
            if qi<len(captures) and captures[qi]==step:
                # 200Hz sensor delivery. Added delays affect policy observations only.
                sample_step=(step//10)*10
                imuidx=200+sample_step-round(options.get("imu_delay_ms",0)*.001/self.dt)
                motidx=200+sample_step-round(options.get("motor_delay_ms",0)*.001/self.dt)
                assert min(imuidx,motidx)>=0
                imu=states[imuidx].copy()
                for option,columns in (("gyro_delay_ms",slice(0,3)),("gravity_delay_ms",slice(3,6))):
                    if option in options:
                        channel_index=200+sample_step-round(options[option]*.001/self.dt)
                        assert channel_index>=0
                        imu[columns]=states[channel_index,columns]
                inject=(options["inject"],realimu[qi]) if "inject" in options else None
                act,newtarget,obs=self.infer(imu,states[motidx],commands[qi],last,inject)
                # SDK PolicyRunner::infer updates previous_ on each inference,
                # independently of when the host adopts its corresponding target.
                last=act.copy()
                heapq.heappush(queue,(int(applies[qi]),qi,act.copy(),newtarget.copy()))
                actors.append(np.r_[t,obs,act,newtarget]);qi+=1
            while queue and queue[0][0]<=step:
                _,_,applied_action,target=heapq.heappop(queue)
            e=np.clip(target,self.ranges[:,0],self.ranges[:,1])-st[6:18]
            errors[21+step]=e;vels[21+step]=st[18:30]
            x=np.stack([errors[21+step-j] for j in (0,10,20)]+[vels[21+step-j] for j in (0,10,20)],axis=1).astype("float32")
            if options.get("actuator")=="network":
                effort=np.empty(12)
                with torch.inference_mode():
                    for kind,net in enumerate(self.nets):
                        xx=torch.from_numpy(x[kind::3]);effort[kind::3]=net(xx).numpy().ravel()
                        ood+=int(((xx-net.mean).abs()>5*net.scale).any(dim=1).sum());total+=4
            else:effort=kp*e-kd*st[18:30]
            lag=options.get("torque_lag_ms",0)*.001
            if lag:
                filtered+=(1-np.exp(-self.dt/lag))*(effort-filtered);effort=filtered.copy()
            saturated+=int((abs(effort)>self.limits).sum())
            d.ctrl[self.aa]=np.clip(effort,-self.limits,self.limits)
            # Same small physical pulse in every main arm; no sustained 7Hz forcing.
            pulse=options.get("pulse",True) and 4.<=t<4.05
            d.xfrc_applied[self.base,3]=.2 if pulse else 0
            if step%10==0:
                # qvel[:3] is world linear velocity. Rotate to body frame.
                vb=np.empty(3);inv=np.r_[d.qpos[3],-d.qpos[4:7]]
                mujoco.mju_rotVecQuat(vb,d.qvel[:3],inv)
                trace.append(np.r_[t,d.qpos[2],rpy(d.qpos[3:7]),st[:3],vb,
                                   st[6:18],st[18:30],target,effort.clip(-self.limits,self.limits)])
            if not np.isfinite(d.qpos).all() or d.qpos[2]<.12 or np.max(abs(rpy(d.qpos[3:7])[:2]))>1.05:
                failure=f"tilt_or_low_base at {t:.4f}s";break
            if step<nsteps:mujoco.mj_step(self.m,d)
        trace=np.array(trace);actors=np.array(actors)
        assert np.array_equal(actors[1:,34:46],actors[:-1,46:58]), "previous action must be the prior inference output"
        scores=[]
        for lo,hi in windows:
            good=trace[:,0]>=lo-start-1e-9;good&=trace[:,0]<hi-start-1e-9
            a=trace[good]
            if failure or len(a)<round((hi-lo)*200)-1:
                scores.append(dict(span_s=[lo,hi],valid=False,reason=failure or "incomplete score"));continue
            scores.append(dict(span_s=[lo,hi],valid=True,gyro_rms_rads=float(np.sqrt(np.mean(a[:,5]**2))),
                               gyro_6_8hz_rms_rads=float(band(a[:,5])),roll_std_deg=float(np.std(a[:,2])*180/np.pi),
                               mean_vx=float(a[:,8].mean()),qdes_group_6_8hz_rad=grouped(band(a[:,35:47])),
                               dq_group_6_8hz_rads=grouped(band(a[:,23:35])),
                               qdes_tracking_rmse_rad=float(np.sqrt(np.mean((a[:,11:23]-a[:,35:47])**2)))))
        return trace,actors,dict(options=options,failure=failure,completed=not failure,scores=scores,
                                 saturation_axis_steps=saturated,network_5std_ood_fraction=ood/max(1,total),
                                 captures=len(actors),planned_captures=len(captures),min_height_m=float(trace[:,1].min()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    p.add_argument("--segments",nargs="+",choices=list(SEGMENTS),default=list(SEGMENTS))
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/"diagnose_roll_factors_snapshot.py").write_text(Path(__file__).read_text())
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    files=[SOURCE/"robot.csv",SOURCE/"policy.csv",SOURCE/"meta.json",POLICY,
           ROOT/"imgo2_description/mjcf/scene.xml",ROOT/"imgo2_description/mjcf/imgo2.xml",
           *(WEIGHTS/f"{n}.pt" for n in ("hip","thigh","shank")),Path(__file__)]
    fingerprints={str(f):sha(f) for f in files}
    assert sha(POLICY)=="8f721f39f1e7d0fc1fff08f73b2840dce7b25d09abdc1c216e55df9ccbc5940f"
    policy=torch.jit.load(str(POLICY)).eval();nets=[torch.jit.load(str(WEIGHTS/f"{n}.pt")).eval() for n in ("hip","thigh","shank")]
    cfg=json.loads((SOURCE/"meta.json").read_text())["config"]
    df=pd.read_csv(SOURCE/"policy.csv");robot=pd.read_csv(SOURCE/"robot.csv")
    assert cfg["policy_to_hardware"]==list(range(12))
    df=df[(df["mode"]==3)&(df.input_captured_ms>=36395)&(df.input_captured_ms<318000)].reset_index(drop=True)
    assert np.all(np.diff(df.input_captured_ms)>0)
    result=dict(source_sha256=fingerprints,python=sys.executable,mujoco=mujoco.__version__,torch=torch.__version__,
                physics_step_s=.0005,sensor_step_s=.005,policy_step_s=.02,
                pulse=dict(t_s=4,duration_s=.05,world_x_torque_nm=.2),
                limits="all added delays are diagnostic hypotheses; logged pipeline is snapshot to host adoption, not motor wire/application latency",
                offline=offline(policy,df,robot,cfg,out),runs={})
    h=Harness(policy,nets,cfg);initial=h.warmup()
    np.savez_compressed(out/"common_initial.npz",qpos=initial[0].qpos,qvel=initial[0].qvel,last=initial[1],target=initial[2],states=initial[3])
    for segment in a.segments:
        reference=None
        for name in a.cases:
            tr,ac,stats=h.run(initial,df,segment,CASES[name])
            if name=="baseline":reference=tr.copy()
            if name=="baseline_repeat":
                assert reference is not None and np.array_equal(reference,tr)
                stats["repeat_bit_identical"]=True
            np.savez_compressed(out/f"{segment}_{name}.npz",trace=tr,actor=ac)
            result["runs"][f"{segment}/{name}"]=stats
            (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
            print(segment,name,stats["failure"] or [(round(s["gyro_6_8hz_rms_rads"],4),round(s["qdes_group_6_8hz_rad"][0],4)) for s in stats["scores"]],flush=True)
    assert all(sha(Path(f))==v for f,v in fingerprints.items())
    result["inputs_unchanged"]=True
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
