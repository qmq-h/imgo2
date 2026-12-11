#pragma once
#include "../deployment_context.h"
#include "function/pitch_kinematics.h"

namespace go_fsm::states {
// Both motion and return use body-space IK; no independent joint interpolation.
class CenterPitchState final : public State {
public:
    CenterPitchState(DeploymentContext&,std::vector<go::JointLimits>,bool returning=false);
    const char* name() const override {return returning_?"PitchReturn":"PitchCentered";}
    void enter(Clock::time_point now) override;
    void run(Clock::time_point now,Event) override;
    const go::Targets& command() const override {return c_.command;}
    bool finished() const {return finished_;}
private:
    DeploymentContext& c_;
    imgo2_pitch::Kinematics kinematics_;
    std::vector<go::JointLimits> limits_;
    bool returning_,finished_=false;
    double start_angle_=0;
    Clock::time_point last_{};
};
}
