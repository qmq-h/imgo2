#pragma once
#include "pitch_geometry_generated.h"
#include "go_safety.h"
#include <vector>

namespace imgo2_pitch {
// Positive angles raise the nose: R_y(-angle) in the X-forward/Y-left/Z-up frame.
Vec3 bodyToWorld(const Vec3& point, double nose_up_rad);
// hip pivot, thigh pivot, knee pivot, foot sphere center, all in base coordinates.
std::array<Vec3,4> legPoints(size_t leg, const std::array<double,3>& q);

class Kinematics {
public:
    explicit Kinematics(const std::vector<float>& hardware_stand);
    std::vector<float> solve(double nose_up_rad) const;
    const std::array<Vec3,4>& anchors() const { return anchors_; }
    // Entire range + local velocity and one-second joint return feasibility.
    void validateRange(double lower, double upper, double speed, double return_s,
                       const std::vector<go::JointLimits>& limits) const;
private:
    std::vector<float> stand_;
    std::array<Vec3,4> anchors_;
};
} // namespace imgo2_pitch
