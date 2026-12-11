#include "center_pitch_state.h"
#include "function/my_myth.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace go_fsm::states {
namespace {constexpr double radians=3.14159265358979323846/180.;}
CenterPitchState::CenterPitchState(DeploymentContext& c,std::vector<go::JointLimits> limits,bool returning)
    :c_(c),kinematics_(c.settings.stand_pose),limits_(std::move(limits)),returning_(returning) {
    kinematics_.validateRange(c.settings.center_pitch_min_deg*radians,c.settings.center_pitch_max_deg*radians,
                             c.settings.center_pitch_speed_deg_s*radians,c.settings.center_pitch_return_s,limits_);
}
void CenterPitchState::enter(Clock::time_point now) {
    c_.entered=now;last_=now;finished_=false;
    if(!returning_) c_.center_pitch_angle_rad=0;
    start_angle_=c_.center_pitch_angle_rad;c_.center_pitch_axis=0;
    c_.goal=c_.fixed;c_.goal.q=c_.settings.stand_pose;
    run(now,Event::None);
}
void CenterPitchState::run(Clock::time_point now,Event) {
    const auto& s=c_.settings;
    const double elapsed=std::chrono::duration<double>(now-c_.entered).count();
    const double actual_dt=std::chrono::duration<double>(now-last_).count();
    if(actual_dt<0) throw std::runtime_error("pitch clock moved backwards");
    // Do not jump by seconds of accumulated angle after a scheduler pause.
    const double dt=std::min(actual_dt,2*s.control_ms/1000.);
    last_=now;
    double rate=0;
    if(returning_) {
        c_.center_pitch_angle_rad=start_angle_*(1-my_myth::quinticProgress(elapsed,s.center_pitch_return_s));
        rate=-start_angle_*my_myth::quinticRate(elapsed,s.center_pitch_return_s);
        finished_=elapsed>=s.center_pitch_return_s;
    } else {
        rate=c_.center_pitch_axis*s.center_pitch_speed_deg_s*radians;
        const double proposed=c_.center_pitch_angle_rad+rate*dt;
        c_.center_pitch_angle_rad=std::clamp(proposed,s.center_pitch_min_deg*radians,s.center_pitch_max_deg*radians);
        if(c_.center_pitch_angle_rad!=proposed ||
           (rate>0 && c_.center_pitch_angle_rad>=s.center_pitch_max_deg*radians) ||
           (rate<0 && c_.center_pitch_angle_rad<=s.center_pitch_min_deg*radians)) rate=0;
    }
    auto target=c_.fixed;
    target.q=kinematics_.solve(c_.center_pitch_angle_rad);
    target.dq.assign(12,0);target.tau.assign(12,0);
    if(rate!=0) {
        constexpr double eps=1e-4;
        const auto before=kinematics_.solve(c_.center_pitch_angle_rad-eps);
        const auto after=kinematics_.solve(c_.center_pitch_angle_rad+eps);
        for(size_t i=0;i<12;++i) target.dq[i]=float((double(after[i])-before[i])/(2*eps)*rate);
    }
    auto checked=target;
    if(go::Safety::clamp(checked,limits_)!=go::ClampResult::Unchanged)
        throw std::runtime_error("pitch target exceeds hardware limits; no per-joint clipping permitted");
    c_.command=std::move(target);
}
}
