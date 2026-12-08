#include "policy_runner.h"
#include <torch/script.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include "function/my_myth.h"
#include "towing_heading_hold.hpp"
#include <stdexcept>
namespace imgo2_sdk {
struct PolicyRunner::Impl {
    torch::jit::script::Module model, towing;
    TowingHeadingHold heading;
    bool loaded=false;
};
PolicyRunner::PolicyRunner(PolicyConfig c, std::filesystem::path towing_model)
    :impl_(new Impl),config_(std::move(c)),previous_(12,0),towing_model_(std::move(towing_model)) {}
PolicyRunner::~PolicyRunner()=default;
void PolicyRunner::load(int threads) {
    if(threads<1) throw std::invalid_argument("torch threads must be positive");
    at::set_num_threads(threads);
    impl_->model=torch::jit::load(config_.model_path.string(),torch::kCPU);
    impl_->model.eval();
    if (!towing_model_.empty()) {
        impl_->towing=torch::jit::load(towing_model_.string(),torch::kCPU);
        impl_->towing.eval();
    }
    impl_->loaded=true;
}
std::vector<float> PolicyRunner::forward(const std::vector<float>& obs) {
    if(!impl_->loaded || obs.size()!=45) throw std::invalid_argument("model not loaded or observation is not 45D");
    for(float v:obs) if(!std::isfinite(v)) throw std::invalid_argument("nonfinite model input");
    torch::NoGradGuard guard;
    auto input=torch::from_blob(const_cast<float*>(obs.data()),{1,45},torch::kFloat32);
    auto output=impl_->model.forward({input});
    if(!output.isTensor()) throw std::runtime_error("policy output is not a tensor");
    auto tensor=output.toTensor().to(torch::kCPU).to(torch::kFloat32).contiguous();
    if(!((tensor.dim()==1 && tensor.size(0)==12) || (tensor.dim()==2 && tensor.size(0)==1 && tensor.size(1)==12)))
        throw std::runtime_error("policy output must be [12] or [1,12]");
    const float* data=tensor.data_ptr<float>();std::vector<float> actions(data,data+12);
    for(float v:actions) if(!std::isfinite(v)) throw std::runtime_error("nonfinite model output");
    return actions;
}
void PolicyRunner::warmup() {
    std::vector<float> nominal(45,0);nominal[5]=-1;
    for(int i=0;i<16;++i) forward(nominal);
    reset();
    if (!towing_model_.empty()) {
        RobotState state;
        state.valid=true;
        state.q=config_.default_pose;
        state.dq.assign(12,0.f);
        infer(state,Velocity{},0);
        reset();
    }
}
void PolicyRunner::reset() {
    previous_.assign(12,0);
    previous_towing_.assign(12,0);
    previous_command_={};
    sequence_=0;
    if (!towing_model_.empty()) {
        impl_->heading.Reset();
        torch::NoGradGuard guard;
        impl_->towing.get_method("reset")({});
    }
}
PolicyResult PolicyRunner::infer(const RobotState& state,const Velocity& cmd,uint64_t generation) {
    PolicyResult result;
    result.command_velocity=cmd;
    if (!towing_model_.empty()) {
        result.command_velocity[0]=std::clamp(cmd[0],-1.f,1.f);
        const auto& q=state.quaternion;
        const auto heading=impl_->heading.UpdateFromQuaternion(q[0],q[1],q[2],q[3],state.gyro[2]);
        result.command_velocity[2]=heading.command_wz;
        result.yaw_ref_rad=heading.reference_yaw;
        result.yaw_rad=heading.yaw;
        result.body_wz_rad_s=heading.body_wz;
    }
    result.observation=buildObservation(state,result.command_velocity,previous_,config_);
    result.actions=clipActions(forward(result.observation),config_);
    result.joint_receive_ns=state.joint_receive_ns;
    result.imu_receive_ns=state.imu_receive_ns;
    result.command=convertAction(result.actions,config_);
    if (!towing_model_.empty()) {
        auto& frame=result.towing_frame;
        frame.reserve(57);
        frame.insert(frame.end(),previous_command_.begin(),previous_command_.end());
        frame.insert(frame.end(),previous_towing_.begin(),previous_towing_.end());
        for (float value:state.gyro) frame.push_back(value*.25f);
        for (float value:my_myth::projectedGravity(state.quaternion)) frame.push_back(value);
        frame.insert(frame.end(),previous_.begin(),previous_.end());
        for (size_t i=0;i<12;++i) frame.push_back(state.q[i]-config_.default_pose[i]);
        for (float value:state.dq) frame.push_back(value*.05f);
        if (!std::all_of(frame.begin(),frame.end(),[](float value){return std::isfinite(value);}))
            throw std::runtime_error("nonfinite towing input");

        torch::NoGradGuard guard;
        auto read=[](torch::Tensor tensor,int count) {
            tensor=tensor.contiguous();
            if (tensor.dim()!=2 || tensor.size(0)!=1 || tensor.size(1)!=count ||
                tensor.scalar_type()!=torch::kFloat32 || !torch::isfinite(tensor).all().item<bool>())
                throw std::runtime_error("invalid towing output");
            const auto* data=tensor.data_ptr<float>();
            return std::vector<float>(data,data+count);
        };
        auto input=torch::from_blob(frame.data(),{1,57},torch::kFloat32);
        result.towing_action=read(impl_->towing.forward({input}).toTensor(),12);
        const auto features=impl_->towing.attr("decoder_hidden").toTensor().select(0,0);
        for (const auto& head:{std::make_pair("velocity_head",2),std::make_pair("force_head",3),
                               std::make_pair("fc_mu",16)}) {
            auto values=read(impl_->towing.attr(head.first).toModule().forward({features}).toTensor(),head.second);
            result.decoder.insert(result.decoder.end(),values.begin(),values.end());
        }
        for (size_t i=0;i<12;++i) {
            auto& action=result.towing_action[i];
            action=std::clamp(action,-1.f,1.f);
            result.command.q[i]+=action*config_.action_scale[i];
        }
        previous_towing_=result.towing_action;
        previous_command_=result.command_velocity;
    }
    previous_=result.actions;result.generation=generation;result.sequence=++sequence_;result.generated=Clock::now();result.observed=state.captured_at;
    return result;
}
}
