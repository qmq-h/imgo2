#include "fsm/deployment_states.h"
#include "function/pitch_kinematics.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#pragma once
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

#define CENTER_CHECK(x) do {if(!(x)) throw std::runtime_error(std::string(#x)+" at "+std::to_string(__LINE__));} while(0)
namespace go_app {
using namespace imgo2_sdk;
using Mode=go_fsm::RobotFSM::Mode;
namespace center_pitch_check_detail {
constexpr double rad=3.14159265358979323846/180.;
inline real_hardware::HardwareState feedback(const go::Targets& target) {
    real_hardware::HardwareState h;h.started=true;h.imu_valid=true;h.joints.resize(12);
    for(size_t i=0;i<12;++i) {
        h.joints[i].valid=true;h.joints[i].feedback.q=target.q[i];h.joints[i].feedback.dq=target.dq[i];
    }
    return h;
}
inline double footError(const std::vector<float>& q,double angle,const imgo2_pitch::Kinematics& model) {
    double worst=0;
    for(size_t leg=0;leg<4;++leg) {
        const auto p=imgo2_pitch::legPoints(leg,{{q[leg*3],q[leg*3+1],q[leg*3+2]}})[3];
        const auto world=imgo2_pitch::bodyToWorld(p,angle);
        for(size_t j=0;j<3;++j) worst=std::max(worst,std::abs(world[j]-model.anchors()[leg][j]));
    }
    return worst;
}
}
inline int runCenteredPitchCheck(const DeploymentConfig& config,const PolicyConfig& p,
    const go::MotorConfig& motors,const RobotAdapter& adapter,const char* trace_path=nullptr) try {
    using namespace center_pitch_check_detail;
    auto d=config;d.center_pitch_enabled=true;
    imgo2_pitch::Kinematics kinematics(d.stand_pose);
    double worst=0;
    for(int i=0;i<=1000;++i) {
        const double angle=(-20.+50.*i/1000.)*rad;
        const auto q=kinematics.solve(angle);
        worst=std::max(worst,footError(q,angle,kinematics));
        for(size_t j=0;j<12;++j) CENTER_CHECK(q[j]>=motors.limits[j].q_min && q[j]<=motors.limits[j].q_max);
    }
    CENTER_CHECK(worst<1e-7);
    for(double bad: {std::numeric_limits<double>::quiet_NaN(),2.}) {
        bool rejected=false;try {kinematics.solve(bad);} catch(const std::exception&) {rejected=true;}
        CENTER_CHECK(rejected);
    }
    for(int field=0;field<5;++field) {
        auto bad=d;
        if(field==0) bad.center_pitch_min_deg=-21;
        if(field==1) bad.center_pitch_max_deg=31;
        if(field==2) bad.center_pitch_speed_deg_s=0;
        if(field==3) bad.center_pitch_return_s=0;
        if(field==4) bad.center_pitch_speed_deg_s=std::numeric_limits<double>::infinity();
        bool rejected=false;try {bad.validate();} catch(const std::exception&) {rejected=true;}
        CENTER_CHECK(rejected);
    }
    // Unsafe range/speed/return changes fail before hardware start.
    auto fast=d;fast.center_pitch_speed_deg_s=100000;
    bool rejected=false;
    try {go_fsm::RobotFSM bad(p,fast,motors,adapter,d.crouch_pose,Clock::time_point{});}
    catch(const std::exception&) {rejected=true;} CENTER_CHECK(rejected);

    std::vector<float> initial;
    for(const auto& bus:motors.buses) initial.insert(initial.end(),bus.start_pose_rad.begin(),bus.start_pose_rad.end());
    d.mapping_confirmed=true;
    auto now=Clock::time_point{};
    go_fsm::RobotFSM fsm(p,d,motors,adapter,initial,now);
    go::Targets target;target.q=initial;target.dq.assign(12,0);
    auto h=feedback(target);
    std::ofstream trace;
    if(trace_path) {
        trace.open(trace_path);CENTER_CHECK(bool(trace));
        trace<<"t_s,mode,pitch_deg";
        for(int i=0;i<12;++i) trace<<",q_"<<i;
        for(int i=0;i<12;++i) trace<<",dq_"<<i;
        trace<<'\n'<<std::setprecision(10);
    }
    bool recording=false;
    auto step=[&](int ticks) {
        for(int n=0;n<ticks;++n) {
            now+=std::chrono::milliseconds(5);h=feedback(target);target=fsm.update(h,{},now);
            auto checked=target;CENTER_CHECK(go::Safety::clamp(checked,motors.limits)==go::ClampResult::Unchanged);
            if(fsm.mode()==Mode::Pitch || fsm.mode()==Mode::PitchReturn) {
                CENTER_CHECK(!fsm.policyActive());CENTER_CHECK(footError(target.q,fsm.pitchDegrees()*rad,kinematics)<1e-7);
                CENTER_CHECK(target.kp==p.fixed_kp && target.kd==p.fixed_kd);
                for(float v:fsm.velocityCommand()) CENTER_CHECK(v==0);
            }
            if(recording && trace) {
                trace<<std::chrono::duration<double>(now.time_since_epoch()).count()<<','
                     <<int(fsm.mode())<<','<<fsm.pitchDegrees();
                for(float q:target.q) trace<<','<<q;
                for(float v:target.dq) trace<<','<<v;
                trace<<'\n';
            }
        }
        h=feedback(target);
    };
    fsm.request(3,h,now);CENTER_CHECK(fsm.mode()==Mode::InitialHold);
    fsm.request(0,h,now);step(920);CENTER_CHECK(fsm.mode()==Mode::StandHold);
    imgo2_input::GamepadCommand g;g.connected=true;g.enter_pitch=true;
    fsm.gamepad(g,h,now);CENTER_CHECK(fsm.mode()==Mode::Pitch);
    CENTER_CHECK(std::abs(fsm.pitchDegrees())<1e-9);recording=true;
    // Y and keyboard 1 cannot enter PPO from Pitch.
    fsm.request(1,h,now);CENTER_CHECK(fsm.mode()==Mode::Pitch);
    g.enter_pitch=false;g.enter_ppo=true;fsm.gamepad(g,h,now);CENTER_CHECK(fsm.mode()==Mode::Pitch);
    g.enter_ppo=false;g.wz=.01f;fsm.gamepad(g,h,now);step(100);
    CENTER_CHECK(std::abs(fsm.pitchDegrees()-5)<1e-5); // Fixed speed, not proportional to travel.
    g.wz=0;fsm.gamepad(g,h,now);const auto held=target.q;step(30);
    CENTER_CHECK(target.q==held);for(float v:target.dq) CENTER_CHECK(v==0);
    g.wz=1;fsm.gamepad(g,h,now);step(600);CENTER_CHECK(std::abs(fsm.pitchDegrees()-30)<1e-9);
    for(float v:target.dq) CENTER_CHECK(v==0);
    // Both thigh and shank move; left/right symmetry follows the URDF geometry.
    CENTER_CHECK(std::abs(target.q[1]-d.stand_pose[1])>.01 && std::abs(target.q[2]-d.stand_pose[2])>.1);
    CENTER_CHECK(std::abs(target.q[7]-d.stand_pose[7])>.1 && std::abs(target.q[8]-d.stand_pose[8])>.1);
    g.connected=false;fsm.gamepad(g,h,now);step(40);CENTER_CHECK(std::abs(fsm.pitchDegrees()-30)<1e-9);
    g.connected=true;g.wz=-.25f;fsm.gamepad(g,h,now);step(1100);
    CENTER_CHECK(std::abs(fsm.pitchDegrees()+20)<1e-9);
    for(float v:target.dq) CENTER_CHECK(v==0);
    // X toggles back, keeping feet anchored over the full one-second return.
    g.wz=0;g.enter_pitch=true;fsm.gamepad(g,h,now);CENTER_CHECK(fsm.mode()==Mode::PitchReturn);
    fsm.request(1,h,now);CENTER_CHECK(fsm.mode()==Mode::PitchReturn);
    step(100);CENTER_CHECK(fsm.mode()==Mode::PitchReturn && std::abs(fsm.pitchDegrees()+10)<1e-6);
    step(99);CENTER_CHECK(fsm.mode()==Mode::PitchReturn);
    step(1);CENTER_CHECK(fsm.mode()==Mode::StandHold && fsm.pitchDegrees()==0);
    fsm.request(1,h,now);CENTER_CHECK(fsm.mode()==Mode::StandHold); // Must settle again.
    step(120);recording=false;fsm.request(1,h,now);CENTER_CHECK(fsm.mode()==Mode::PPO);
    fsm.request(3,h,now);CENTER_CHECK(fsm.mode()==Mode::PPO); // No PPO-to-Pitch shortcut.
    fsm.request(0,h,now);CENTER_CHECK(fsm.mode()==Mode::Standing);
    step(520);CENTER_CHECK(fsm.mode()==Mode::StandHold); // Existing 2s PPO return is retained.
    fsm.request(3,h,now);CENTER_CHECK(fsm.mode()==Mode::Pitch);
    fsm.velocity('d');step(100);CENTER_CHECK(std::abs(fsm.pitchDegrees()-5)<1e-5);
    fsm.velocity(' ');step(10);CENTER_CHECK(std::abs(fsm.pitchDegrees()-5)<1e-5);
    // New entry resets its reference, A returns via the same body trajectory.
    g={};g.connected=true;g.stand=true;fsm.gamepad(g,h,now);
    CENTER_CHECK(fsm.mode()==Mode::PitchReturn);step(320);CENTER_CHECK(fsm.mode()==Mode::StandHold);
    fsm.request(3,h,now);CENTER_CHECK(fsm.mode()==Mode::Pitch && fsm.pitchDegrees()==0);
    fsm.velocity('a');step(60);CENTER_CHECK(fsm.pitchDegrees()<0);
    fsm.request(9,h,now);CENTER_CHECK(fsm.mode()==Mode::Pitch); // Preserve old B restriction.
    fsm.request(0,h,now);step(320);CENTER_CHECK(fsm.mode()==Mode::StandHold);
    fsm.request(9,h,now);CENTER_CHECK(fsm.mode()==Mode::Crouching);
    step(900);CENTER_CHECK(fsm.mode()==Mode::Passive);
    std::cout<<"Pitch IK/FSM/range/fixed speed/hold/X/A/PPO gating/return passed; max FK error "<<worst<<" m\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}

#undef CENTER_CHECK
} // namespace go_app
