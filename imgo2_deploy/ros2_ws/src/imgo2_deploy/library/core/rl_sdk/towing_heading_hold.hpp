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
