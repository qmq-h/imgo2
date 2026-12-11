// Deterministic headless MuJoCo A/B for the deploy-side towing heading hold.
//
// It drives the *production* classes from imgo2_deploy/ros2_ws/src/imgo2_deploy:
//   RL::InitTowing / RL::RunPolicyStep (rl_sdk.cpp, incl. towing_heading_hold.hpp),
//   MujocoMotorPd (per-physics-step PD) and MujocoFeedback (feedback delays),
// with the same TorchScript models, MJCF scene and YAML as `rl_sim_mujoco`.
// It does not start the GUI, the FSM (Passive/GetUp) or wall-clock loops: the
// robot is placed at the default stand pose, held with fixed PD, then the towing
// state is entered deterministically. That is the same simplification already
// used by scripts/mujoco_policy_benchmark.cpp for the PPO comparisons.
//
// Usage: towing_heading_benchmark <scene_name> <hold 0|1> <out.csv>
//            [cart_mass_kg=10] [vx=0.5] [tow_s=12]
#include <ATen/Parallel.h>
#include <mujoco/mujoco.h>
#include "mujoco_feedback.hpp"
#include "mujoco_motor_pd.hpp"
#include "rl_sdk.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr int kControlStride = 10;   // 0.5 ms physics * 10 = 5 ms control
constexpr int kPolicyStride = 40;    // 0.5 ms physics * 40 = 20 ms policy
constexpr double kStandS = 2.0;
constexpr double kWarmupS = 1.0;

double WrapPi(double a)
{
    return std::remainder(a, 2.0 * M_PI);
}

std::array<double, 2> Rpy(const double* q)
{
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
            std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0))};
}

double Yaw(const double* q)
{
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

class BenchRL : public RL
{
public:
    std::vector<float> Forward() override
    {
        const auto clamped = ComputeObservation();
        auto actions = model->forward({clamped});
        const auto lower = params.Get<std::vector<float>>("clip_actions_lower");
        const auto upper = params.Get<std::vector<float>>("clip_actions_upper");
        if (actions.size() != lower.size() || actions.size() != upper.size())
            throw std::runtime_error("PPO action/clip dimension mismatch");
        for (std::size_t i = 0; i < actions.size(); ++i)
        {
            if (!std::isfinite(actions[i])) throw std::runtime_error("Nonfinite PPO action");
            actions[i] = std::clamp(actions[i], lower[i], upper[i]);
        }
        return actions;
    }
    void GetState(RobotState<float>*) override {}
    void SetCommand(const RobotCommand<float>*) override {}
};

void ConfigureCartMass(mjModel* m, mjData* d, double cart_mass_kg)
{
    constexpr double deck_mass = 0.8;
    constexpr double wheel_mass = 0.05;
    constexpr double fixed_mass = deck_mass + 4.0 * wheel_mass;
    constexpr double ballast_unit_inertia = 0.015;
    const double ballast_mass = cart_mass_kg - fixed_mass;
    if (ballast_mass <= 0.0) throw std::runtime_error("cart mass below deck + wheels");
    const int id = mj_name2id(m, mjOBJ_BODY, "cart_ballast");
    if (id < 0) throw std::runtime_error("towing scene missing cart_ballast");
    m->body_mass[id] = ballast_mass;
    for (int axis = 0; axis < 3; ++axis)
        m->body_inertia[3 * id + axis] = ballast_unit_inertia * ballast_mass;
    mj_setConst(m, d);
    mj_forward(m, d);
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc < 4 || argc > 7)
        {
            std::cerr << "usage: " << argv[0]
                      << " <scene_name> <hold 0|1> <out.csv> [cart_mass_kg=10] [vx=0.5] [tow_s=12]\n";
            return 2;
        }
        const std::string scene_name = argv[1];
        const bool hold = std::stoi(argv[2]) != 0;
        const std::string out_path = argv[3];
        const double cart_mass_kg = argc > 4 ? std::stod(argv[4]) : 10.0;
        const double vx_command = argc > 5 ? std::stod(argv[5]) : 0.5;
        const double tow_s = argc > 6 ? std::stod(argv[6]) : 12.0;
        if (!std::isfinite(cart_mass_kg) || cart_mass_kg < 5.0 || cart_mass_kg > 15.0)
            throw std::runtime_error("cart mass must be in [5, 15] kg");
        if (!std::isfinite(vx_command) || std::fabs(vx_command) > 1.0)
            throw std::runtime_error("vx command must be in [-1, 1] m/s");
        if (!std::isfinite(tow_s) || tow_s <= 0.0) throw std::runtime_error("tow_s must be positive");

        at::set_num_threads(1);

        BenchRL rl;
        rl.robot_name = "imgo2";
        rl.ang_vel_axis = "body";
        rl.ReadYaml("imgo2", "base.yaml");
        if (!rl.params.Has("dt") || !rl.params.Has("joint_mapping"))
            throw std::runtime_error("base.yaml did not load");
        rl.InitTowing();

        const auto mapping = rl.params.Get<std::vector<int>>("joint_mapping");
        const auto q0 = rl.params.Get<std::vector<float>>("default_dof_pos");
        const auto fixed_kp = rl.params.Get<std::vector<float>>("fixed_kp");
        const auto fixed_kd = rl.params.Get<std::vector<float>>("fixed_kd");
        const auto rl_kp = rl.params.Get<std::vector<float>>("rl_kp");
        const auto rl_kd = rl.params.Get<std::vector<float>>("rl_kd");
        const double motor_delay_ms = rl.params.Get<double>("mujoco_motor_feedback_delay_ms", 0.0);
        const double imu_delay_ms = rl.params.Get<double>("mujoco_imu_feedback_delay_ms", 0.0);
        if (mapping.size() != 12 || q0.size() != 12) throw std::runtime_error("bad deploy config");

        const std::string scene_path = std::string(IMGO2_MODEL_DIR) + "/mjcf/" + scene_name + ".xml";
        char error[2048] = {};
        mjModel* m = mj_loadXML(scene_path.c_str(), nullptr, error, sizeof(error));
        if (!m) throw std::runtime_error(std::string("mj_loadXML: ") + error);
        mjData* d = mj_makeData(m);
        if (!d) throw std::runtime_error("mj_makeData failed");
        ConfigureCartMass(m, d, cart_mass_kg);

        const int base_id = mj_name2id(m, mjOBJ_BODY, "base");
        const int cart_id = mj_name2id(m, mjOBJ_BODY, "cart_base");
        const int root_joint = mj_name2id(m, mjOBJ_JOINT, "root");
        if (base_id < 0 || cart_id < 0 || root_joint < 0) throw std::runtime_error("missing base/cart/root");
        const int root_qadr = m->jnt_qposadr[root_joint];
        const int root_vadr = m->jnt_dofadr[root_joint];

        std::array<int, 12> joint_qadr{}, joint_vadr{}, act_id{};
        for (int i = 0; i < 12; ++i)
        {
            const int actuator = mapping[i];
            if (actuator < 0 || actuator >= m->nu) throw std::runtime_error("bad joint mapping");
            const int joint = m->actuator_trnid[2 * actuator];
            joint_qadr[i] = m->jnt_qposadr[joint];
            joint_vadr[i] = m->jnt_dofadr[joint];
            act_id[i] = actuator;
        }

        // Default stand pose; free joint is wxyz. Place feet on the floor.
        d->qpos[root_qadr + 0] = 0.0;
        d->qpos[root_qadr + 1] = 0.0;
        d->qpos[root_qadr + 2] = 0.32;
        d->qpos[root_qadr + 3] = 1.0;
        d->qpos[root_qadr + 4] = 0.0;
        d->qpos[root_qadr + 5] = 0.0;
        d->qpos[root_qadr + 6] = 0.0;
        for (int i = 0; i < 12; ++i) d->qpos[joint_qadr[i]] = q0[i];
        std::fill(d->qvel, d->qvel + m->nv, 0.0);
        mj_forward(m, d);

        std::array<int, 4> foot_geoms{};
        for (int f = 0; f < 4; ++f)
        {
            const std::array<const char*, 4> legs = {"FL_FOOT", "FR_FOOT", "RL_FOOT", "RR_FOOT"};
            const int body = mj_name2id(m, mjOBJ_BODY, legs[f]);
            foot_geoms[f] = -1;
            for (int g = 0; g < m->ngeom; ++g)
                if (m->geom_bodyid[g] == body && m->geom_type[g] == mjGEOM_SPHERE) foot_geoms[f] = g;
            if (foot_geoms[f] < 0) throw std::runtime_error("missing foot sphere");
        }
        double min_bottom = 1e9;
        for (int f = 0; f < 4; ++f)
            min_bottom = std::min(min_bottom,
                d->geom_xpos[3 * foot_geoms[f] + 2] - m->geom_size[3 * foot_geoms[f]]);
        d->qpos[root_qadr + 2] += 0.001 - min_bottom;
        mj_forward(m, d);

        MujocoMotorPd pd;
        pd.Bind(m, mapping);
        MujocoFeedback feedback;
        feedback.Configure(m, mapping, motor_delay_ms, imu_delay_ms);

        std::vector<float> target = q0;
        std::vector<float> zero(12, 0.0f);

        std::ofstream csv(out_path);
        if (!csv) throw std::runtime_error("cannot open " + out_path);
        csv << std::setprecision(10);
        csv << "t_s,phase,hold,yaw_rad,yaw_ref_rad,yaw_err_rad,cmd_wz,base_x,base_y,base_z,roll,"
               "pitch,vx_world,vy_world,cart_x\n";

        const int total_steps = static_cast<int>(std::lround((kStandS + kWarmupS + tow_s) / m->opt.timestep));
        const int tow_start_step = static_cast<int>(std::lround(kStandS / m->opt.timestep));
        const int drive_start_step = static_cast<int>(std::lround((kStandS + kWarmupS) / m->opt.timestep));

        bool towing = false;
        bool have_reference = false;
        double yaw_ref = 0.0;
        double yaw_err_max = 0.0;
        double yaw_err_sq = 0.0;
        double lateral_max = 0.0;
        double yaw_at_towing = 0.0;
        double base_x_at_towing = 0.0;
        double base_x_end = 0.0, base_y_end = 0.0;
        double cart_x_end = 0.0;
        long log_rows = 0, yaw_samples = 0, wz_saturated = 0;
        bool fall = false;
        std::string failure;
        const double wz_limit = 0.8;

        for (int step = 0; step < total_steps; ++step)
        {
            mj_step(m, d);
            feedback.Sample(m, d);
            const double t = d->time;

            if (!towing && step >= tow_start_step)
            {
                towing = true;
                yaw_at_towing = Yaw(d->qpos + root_qadr + 3);
                base_x_at_towing = d->qpos[root_qadr + 0];
                target = q0; // keep standing target until the first policy step
            }

            const bool control_tick = (step % kControlStride == 0);
            const bool policy_tick = (step % kPolicyStride == 0);
            if (control_tick)
            {
                MujocoFeedback::State sample;
                const bool ready = feedback.Read(t, sample);

                if (!towing)
                {
                    pd.Publish(target, zero, fixed_kp, fixed_kd, zero);
                }
                else if (ready)
                {
                    rl.obs.ang_vel = {static_cast<float>(sample.imu.gyro[0]),
                                     static_cast<float>(sample.imu.gyro[1]),
                                     static_cast<float>(sample.imu.gyro[2])};
                    rl.obs.base_quat = {static_cast<float>(sample.imu.quat[0]),
                                        static_cast<float>(sample.imu.quat[1]),
                                        static_cast<float>(sample.imu.quat[2]),
                                        static_cast<float>(sample.imu.quat[3])};
                    for (int i = 0; i < 12; ++i)
                    {
                        rl.obs.dof_pos[i] = static_cast<float>(sample.motors.q[i]);
                        rl.obs.dof_vel[i] = static_cast<float>(sample.motors.dq[i]);
                    }
                    const double vx = step >= drive_start_step ? vx_command : 0.0;
                    rl.obs.commands = {static_cast<float>(vx), 0.0f, 0.0f};

                    if (policy_tick)
                    {
                        if (!rl.RunPolicyStep(nullptr, hold))
                            throw std::runtime_error("RunPolicyStep failed");
                        if (!have_reference)
                        {
                            yaw_ref = yaw_at_towing;
                            have_reference = true;
                        }
                        target = rl.output_dof_pos;
                        if (target.size() != 12 || !std::all_of(target.begin(), target.end(),
                                [](float v) { return std::isfinite(v); }))
                            throw std::runtime_error("nonfinite joint target");
                    }
                    pd.Publish(target, zero, rl_kp, rl_kd, zero);
                }

                if (towing)
                {
                    const auto rpy = Rpy(d->qpos + root_qadr + 3);
                    const double yaw = Yaw(d->qpos + root_qadr + 3);
                    const double yaw_err = have_reference ? WrapPi(yaw - yaw_ref) : 0.0;
                    const double cmd_wz = rl.obs.commands.size() == 3 ? rl.obs.commands[2] : 0.0;
                    csv << t << ",towing," << (hold ? 1 : 0) << ',' << yaw << ',' << yaw_ref << ','
                        << yaw_err << ',' << cmd_wz << ','
                        << d->qpos[root_qadr + 0] << ',' << d->qpos[root_qadr + 1] << ','
                        << d->qpos[root_qadr + 2] << ',' << rpy[0] << ',' << rpy[1] << ','
                        << d->qvel[root_vadr + 0] << ',' << d->qvel[root_vadr + 1] << ','
                        << d->xpos[3 * cart_id + 0] << '\n';
                    ++log_rows;
                    if (std::fabs(cmd_wz) >= wz_limit * 0.999) ++wz_saturated;
                    if (have_reference)
                    {
                        yaw_err_max = std::max(yaw_err_max, std::fabs(yaw_err));
                        yaw_err_sq += yaw_err * yaw_err;
                        ++yaw_samples;
                    }
                    lateral_max = std::max(lateral_max, std::fabs(d->qpos[root_qadr + 1]));
                    base_x_end = d->qpos[root_qadr + 0];
                    base_y_end = d->qpos[root_qadr + 1];
                    cart_x_end = d->xpos[3 * cart_id + 0];
                    if (d->qpos[root_qadr + 2] < 0.15 || std::fabs(rpy[0]) > 0.8 || std::fabs(rpy[1]) > 0.8)
                    {
                        fall = true;
                        failure = "fall";
                        break;
                    }
                }
            }
        }

        const double yaw_rms = yaw_samples ? std::sqrt(yaw_err_sq / yaw_samples) : 0.0;
        std::cout << std::setprecision(6)
                  << "{\"hold\":" << (hold ? 1 : 0)
                  << ",\"scene\":\"" << scene_name << "\""
                  << ",\"cart_mass_kg\":" << cart_mass_kg
                  << ",\"vx\":" << vx_command
                  << ",\"rows\":" << log_rows
                  << ",\"yaw_err_max_deg\":" << yaw_err_max * 180.0 / M_PI
                  << ",\"yaw_err_rms_deg\":" << yaw_rms * 180.0 / M_PI
                  << ",\"lateral_max_m\":" << lateral_max
                  << ",\"distance_m\":" << (base_x_end - base_x_at_towing)
                  << ",\"final_yaw_deg\":" << (have_reference ? WrapPi(Yaw(d->qpos + root_qadr + 3) - yaw_ref) * 180.0 / M_PI : 0.0)
                  << ",\"wz_saturated\":" << wz_saturated
                  << ",\"fell\":" << (fall ? 1 : 0)
                  << ",\"failure\":\"" << failure << "\""
                  << ",\"base_end\":[" << base_x_end << ',' << base_y_end << ']'
                  << ",\"cart_x_end\":" << cart_x_end
                  << "}" << std::endl;

        mj_deleteData(d);
        mj_deleteModel(m);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "towing_heading_benchmark: " << e.what() << std::endl;
        return 1;
    }
}
