#pragma once
#include "../deployment_context.h"
namespace go_fsm::states {
class PPOState final : public State {
public:
    explicit PPOState(DeploymentContext& c, const char* name = "PPO"):c_(c),name_(name){}
    const char* name() const override {return name_;}
    const go::Targets& command() const override {return c_.command;}
    void enter(Clock::time_point now) override;
    void run(Clock::time_point now,Event) override;
private:
    DeploymentContext& c_;
    const char* name_;
};
}
