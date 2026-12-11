#pragma once
#include "deployment_context.h"
#include "states/stand_state.h"
#include "states/passive_state.h"
#include "states/center_pitch_state.h"
#include "states/go_test_state.h"
#include "hardware/robot_adapter.h"
#include "input/controller_input.h"
#include "sdk/rl_sdk.h"
namespace go_fsm {
class RobotFSM {
public:
    enum class Mode {InitialHold,Standing,StandHold,PPO,Crouching,Passive,Fault,Pitch,PitchReturn,GoTest};
    RobotFSM(const imgo2_sdk::PolicyConfig&,const imgo2_sdk::DeploymentConfig&,
             const go::MotorConfig&,const imgo2_sdk::RobotAdapter&,const std::vector<float>& initial,
             Clock::time_point now);
    std::string request(int digit,const real_hardware::HardwareState&,Clock::time_point now);
    const go::Targets& update(const real_hardware::HardwareState&,const PolicyResult&,Clock::time_point now);
    void fault(const std::string&,Clock::time_point now);
    void velocity(char key);
    // 手柄：A=站起(0)、B=趴下(9)、Y=进入PPO(1)、X=从StandHold进入俯仰(Pitch)、
    // LB=从StandHold进入GO_TEST；键盘 4 也可进入 GO_TEST。
    // 左/右摇杆在 PPO 下映射到速度，Pitch 下右摇杆水平映射到机身 pitch 速度。
    // 返回给用户看的提示（空 = 无状态切换）。command.connected=false 时速度清零。
    std::string gamepad(const imgo2_input::GamepadCommand& command,
                        const real_hardware::HardwareState& h,Clock::time_point now);
    Mode mode() const {return mode_;}
    const char* name() const {return machine_.name();}
    bool policyActive() const {return mode_==Mode::PPO;}
    uint64_t generation() const {return c_.generation;}
    const imgo2_sdk::Velocity& velocityCommand() const {return velocity_;}
    const std::string& error() const {return error_;}
    // Telemetry for fsm_check: centered-pitch target (rad). Legacy PitchState removed.
    double pitchTarget() const {return c_.settings.center_pitch_enabled ? c_.center_pitch_angle_rad : 0.;}
    double pitchDegrees() const {return pitchTarget()*180./3.14159265358979323846;}
    int goTestIndex() const {return go_test_?go_test_->index():-1;}
    const std::string& goTestLeg() const {static const std::string empty;return go_test_?go_test_->legName():empty;}
    const std::string& goTestJoint() const {static const std::string empty;return go_test_?go_test_->jointName():empty;}
private:
    void change(Mode,const char* name,Clock::time_point now);
    bool beginMotion(Mode,const char*,const std::vector<float>&,double,const real_hardware::HardwareState&,Clock::time_point,std::string&);
    bool ready(const real_hardware::HardwareState&,Clock::time_point now);
    DeploymentContext c_;
    FSM machine_;
    states::StandState* stand_=nullptr;
    states::PassiveState* crouch_=nullptr;
    states::CenterPitchState* center_return_=nullptr;
    states::GoTestState* go_test_=nullptr;
    go::MotorConfig motors_;
    imgo2_sdk::RobotAdapter adapter_;
    std::vector<float> stand_goal_;
    Mode mode_=Mode::InitialHold;
    imgo2_sdk::Velocity velocity_{{0,0,0}};
    Clock::time_point settled_{};
    bool settling_=false;
    std::string error_;
};
}
