#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

class TowingHeadingHold
{
public:
    struct Sample
    {
        float reference_yaw;
        float yaw;
        float body_wz;
        float command_wz;
    };

    Sample UpdateFromQuaternion(float w, float x, float y, float z, float body_wz)
    {
        const float norm_squared = w*w + x*x + y*y + z*z;
        if (!std::isfinite(norm_squared) || norm_squared <= 0.f)
            throw std::runtime_error("Invalid Towing heading quaternion");
        // The body-to-world quaternion is wxyz. This formula also handles small norm deviations.
        const float yaw = std::atan2(2.f*(w*z + x*y), w*w + x*x - y*y - z*z);
        return Update(yaw, body_wz);
    }

    void Reset() { reference_yaw_.reset(); }

    Sample Update(float yaw, float body_wz)
    {
        if (!std::isfinite(yaw) || !std::isfinite(body_wz))
            throw std::runtime_error("Nonfinite Towing heading feedback");
        if (!reference_yaw_)
            reference_yaw_ = yaw;

        // Same gains and command limit as the towing evaluation harness.
        constexpr float two_pi = 6.28318530718f;
        const float error = std::remainder(*reference_yaw_ - yaw, two_pi);
        const float command = std::clamp(1.5f * error - 0.3f * body_wz, -0.8f, 0.8f);
        return {*reference_yaw_, yaw, body_wz, command};
    }

private:
    std::optional<float> reference_yaw_;
};
