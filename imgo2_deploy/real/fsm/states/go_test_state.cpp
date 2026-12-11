#include "go_test_state.h"
#include "function/my_myth.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
namespace go_fsm::states {
namespace {
std::string lower(std::string s) {
    for(char& c:s) c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
int legIndex(std::string s,std::string& canonical) {
    s=lower(s);
    if(s.rfind("leg_",0)==0) s=s.substr(4);
    if(s=="fl") {canonical="leg_fl";return 0;}
    if(s=="fr") {canonical="leg_fr";return 1;}
    if(s=="bl") {canonical="leg_bl";return 2;}
    if(s=="br") {canonical="leg_br";return 3;}
    throw std::invalid_argument("GO_TEST leg must be FL/FR/BL/BR or leg_fl/leg_fr/leg_bl/leg_br");
}
int jointIndex(std::string s,std::string& canonical) {
    s=lower(s);
    if(s=="hip" || s=="0") {canonical="hip";return 0;}
    if(s=="thigh" || s=="1") {canonical="thigh";return 1;}
    if(s=="shank" || s=="2") {canonical="shank";return 2;}
    throw std::invalid_argument("GO_TEST joint must be hip/thigh/shank or 0/1/2");
}
}
GoTestState::GoTestState(DeploymentContext& context,const go::MotorConfig& motors)
    :c_(context),limits_(motors.limits) {
    if(limits_.size()!=12) throw std::invalid_argument("GO_TEST requires 12 joint limits");
    if(c_.settings.stand_pose.size()!=12) throw std::invalid_argument("GO_TEST requires 12-joint stand_pose");
    int leg=legIndex(c_.settings.go_test_leg,leg_name_);
    int joint=jointIndex(c_.settings.go_test_joint,joint_name_);
    index_=leg*3+joint;
    if(!std::isfinite(c_.settings.go_test_amplitude_rad) || c_.settings.go_test_amplitude_rad<=0 ||
       !std::isfinite(c_.settings.go_test_frequency_hz) || c_.settings.go_test_frequency_hz<=0 ||
       !std::isfinite(c_.settings.go_test_kp) || c_.settings.go_test_kp<0 ||
       !std::isfinite(c_.settings.go_test_kd) || c_.settings.go_test_kd<0)
        throw std::invalid_argument("invalid GO_TEST amplitude/frequency/gains");
}
void GoTestState::enter(Clock::time_point now) {
    c_.entered=now;
    c_.goal=c_.fixed;c_.goal.q=c_.settings.stand_pose;
    c_.command=c_.fixed;c_.command.q=c_.settings.stand_pose;
    c_.command.dq.assign(12,0);c_.command.tau.assign(12,0);
    // The selected joint keeps its measured entry angle; the other joints hold stand_pose.
    if(c_.measured.size()!=12 || !std::isfinite(c_.measured[size_t(index_)]))
        throw std::runtime_error("GO_TEST requires finite measured joint angles");
    q0_=double(c_.measured[size_t(index_)]);
    c_.command.q[size_t(index_)]=float(q0_);
    // Start from the exact previous command gains and blend all 12 joints
    // toward the GO_TEST motion gains (25/0.8) over blend_s.
    start_kp_=c_.previous.kp;start_kd_=c_.previous.kd;
    if(start_kp_.size()!=12 || start_kd_.size()!=12)
        throw std::runtime_error("GO_TEST requires 12-joint previous gains");
    c_.command.kp=start_kp_;c_.command.kd=start_kd_;
}
void GoTestState::run(Clock::time_point now,Event) {
    // Position follows the same small sine as before; velocity target is 0
    // (deliberately NOT dq/dt of the sine).
    const double t=std::chrono::duration<double>(now-c_.entered).count();
    const double omega=2.0*my_myth::pi*double(c_.settings.go_test_frequency_hz);
    const double q=q0_+double(c_.settings.go_test_amplitude_rad)*std::sin(omega*t);
    c_.command.q=c_.settings.stand_pose;
    c_.command.q[size_t(index_)]=float(my_myth::clamp(q,
        double(limits_[size_t(index_)].q_min),double(limits_[size_t(index_)].q_max)));
    c_.command.dq.assign(12,0);
    const float blend=float(my_myth::quinticProgress(t,c_.settings.blend_s));
    for(std::size_t i=0;i<12;++i) {
        const float target_kp=float(c_.settings.go_test_kp);
        const float target_kd=float(c_.settings.go_test_kd);
        c_.command.kp[i]=(1.f-blend)*start_kp_[i]+blend*target_kp;
        c_.command.kd[i]=(1.f-blend)*start_kd_[i]+blend*target_kd;
    }
    c_.command.tau.assign(12,0);
    c_.goal=c_.fixed;c_.goal.q=c_.settings.stand_pose;
}
}
