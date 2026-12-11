#pragma once
#include "real_config.h"
#include "sdk/robot_types.h"
#include <filesystem>
#include <string>
namespace imgo2_sdk {
// 控制输入源：1 = 键盘（0/1/9 + WASDQE），2 = 手柄（左/右摇杆 + A/B/Y）。
enum class InputSource { Keyboard, Gamepad };
struct DeploymentConfig {
    DeploymentConfig();
    int control_ms=5,policy_ms=20,result_timeout_ms=100,torch_threads=1;
    double stand_s=8,return_stand_s=2,crouch_s=8,blend_s=.5,settle_s=.5;
    float position_tolerance=.1f,velocity_tolerance=.5f;
    Velocity velocity_limits{{.5f,.2f,.5f}};
    InputSource input_source = InputSource::Keyboard;
    // Logical output-side radians, hardware order FL/FR/BL/BR, hip/thigh/shank.
    std::vector<float> stand_pose, crouch_pose;
    double crouch_settle_s=.2,crouch_arrival_timeout_s=2;
    float crouch_position_tolerance=.05f,crouch_velocity_tolerance=.5f;
    // Centered-pitch controller (the only pitch implementation; legacy PitchState removed).
    bool center_pitch_enabled=false;
    double center_pitch_min_deg=-20,center_pitch_max_deg=30;
    double center_pitch_speed_deg_s=10,center_pitch_return_s=1;
    // GO_TEST: one selected leg/joint sinusoid around its current angle while
    // the other joints hold stand_pose. --test-log writes a separate CSV.
    std::string go_test_leg="leg_fl";       // FL/FR/BL/BR or leg_fl/...
    std::string go_test_joint="thigh";      // hip/thigh/shank or 0/1/2
    double go_test_amplitude_rad=0.01;      // position sine ± around entry angle
    double go_test_frequency_hz=1.0;
    double go_test_kp=25.0;
    double go_test_kd=0.8;
    std::vector<int> policy_to_hardware;
    bool mapping_confirmed=false;
    void validate() const;
    static DeploymentConfig load(const std::filesystem::path& path);
};
}
