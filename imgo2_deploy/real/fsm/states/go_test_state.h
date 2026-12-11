#pragma once
#include "../deployment_context.h"
#include "config/real_config.h"
#include <string>
#include <vector>
namespace go_fsm::states {
// GO_TEST: one selected leg/joint follows a small sine (dq target 0). All 12
// joints blend from their stand gains to go_test_kp/kd over blend_s; the other 11
// hold stand_pose but also use the motion gains. Diagnostic state only (no PPO).
class GoTestState final : public State {
public:
    GoTestState(DeploymentContext&,const go::MotorConfig&);
    const char* name() const override {return "GO_TEST";}
    void enter(Clock::time_point now) override;
    void run(Clock::time_point now,Event event) override;
    const go::Targets& command() const override {return c_.command;}
    int index() const {return index_;}
    const std::string& legName() const {return leg_name_;}
    const std::string& jointName() const {return joint_name_;}
    double baseAngle() const {return q0_;}
private:
    DeploymentContext& c_;
    std::vector<go::JointLimits> limits_;
    int index_=0;
    std::string leg_name_,joint_name_;
    double q0_=0;
    std::vector<float> start_kp_,start_kd_;
};
}
