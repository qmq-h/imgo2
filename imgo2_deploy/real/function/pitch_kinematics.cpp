#include "pitch_kinematics.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace imgo2_pitch {
namespace {
constexpr double pi=3.14159265358979323846;
Vec3 add(const Vec3& a,const Vec3& b) {return {{a[0]+b[0],a[1]+b[1],a[2]+b[2]}};}
Vec3 rx(const Vec3& v,double a) {
    const double c=std::cos(a),s=std::sin(a);
    return {{v[0],c*v[1]-s*v[2],s*v[1]+c*v[2]}};
}
Vec3 ry(const Vec3& v,double a) {
    const double c=std::cos(a),s=std::sin(a);
    return {{c*v[0]+s*v[2],v[1],-s*v[0]+c*v[2]}};
}
double wrap(double a) {return std::remainder(a,2*pi);}
}
Vec3 bodyToWorld(const Vec3& p,double angle) {return ry(p,-angle);}
std::array<Vec3,4> legPoints(size_t leg,const std::array<double,3>& q) {
    const auto& g=kLegs.at(leg);
    const auto thigh=add(g.hip,rx(g.thigh,q[0]));
    const auto knee=add(thigh,rx(ry(g.shank,q[1]),q[0]));
    const auto foot=add(knee,rx(ry(g.foot,q[1]+q[2]),q[0]));
    return {{g.hip,thigh,knee,foot}};
}
Kinematics::Kinematics(const std::vector<float>& stand):stand_(stand) {
    if(stand.size()!=12) throw std::invalid_argument("pitch requires 12 stand joints");
    for(size_t leg=0;leg<4;++leg) {
        std::array<double,3> q;
        for(size_t j=0;j<3;++j) {
            q[j]=stand[leg*3+j];
            if(!std::isfinite(q[j]) || q[j]<kLegs[leg].lower[j] || q[j]>kLegs[leg].upper[j])
                throw std::invalid_argument("pitch stand pose exceeds model joint limits");
        }
        anchors_[leg]=legPoints(leg,q)[3];
    }
    // This analytic branch is the robot's normal bent-knee stance.
    const auto recovered=solve(0);
    for(size_t i=0;i<12;++i) if(std::abs(recovered[i]-stand[i])>1e-5)
        throw std::invalid_argument("pitch stand pose uses an unsupported IK branch");
}
std::vector<float> Kinematics::solve(double angle) const {
    if(!std::isfinite(angle)) throw std::invalid_argument("nonfinite pitch angle");
    std::vector<float> result(12);
    for(size_t leg=0;leg<4;++leg) {
        const auto& g=kLegs[leg];
        // Inverse body transform, about the base collision-box center (0,0,0).
        auto p=ry(anchors_[leg],angle);
        for(size_t j=0;j<3;++j) p[j]-=g.hip[j];
        const double lateral=g.thigh[1]+g.shank[1]+g.foot[1];
        const double planar2=p[1]*p[1]+p[2]*p[2]-lateral*lateral;
        if(planar2<=1e-10) throw std::runtime_error("pitch target outside hip workspace");
        const double z=-std::sqrt(planar2);
        const double hip=wrap(std::atan2(p[1],-p[2])-std::atan2(lateral,-z));
        const double x=g.thigh[0]-p[0],height=-z;
        const double l1=-g.shank[2],l2=std::hypot(g.foot[0],g.foot[2]);
        const double foot_offset=std::atan2(-g.foot[0],-g.foot[2]);
        const double cosine=(x*x+height*height-l1*l1-l2*l2)/(2*l1*l2);
        if(cosine<=-1+1e-8 || cosine>=1-1e-8)
            throw std::runtime_error("pitch target outside leg workspace or near singularity");
        const double effective_knee=-std::acos(cosine);
        const double knee=effective_knee-foot_offset;
        const double thigh=std::atan2(x,height)-std::atan2(l2*std::sin(effective_knee),l1+l2*std::cos(effective_knee));
        const std::array<double,3> q{{hip,thigh,knee}};
        for(size_t j=0;j<3;++j) {
            if(!std::isfinite(q[j]) || q[j]<g.lower[j] || q[j]>g.upper[j])
                throw std::runtime_error("pitch IK exceeds model joint limits");
            result[leg*3+j]=float(q[j]);
        }
    }
    return result;
}
void Kinematics::validateRange(double lower,double upper,double speed,double return_s,
                               const std::vector<go::JointLimits>& limits) const {
    constexpr double epsilon=1e-4;
    for(int step=0;step<=400;++step) {
        const double a=lower+(upper-lower)*step/400.;
        const auto q=solve(a),before=solve(a-epsilon),after=solve(a+epsilon);
        for(size_t i=0;i<12;++i) {
            const auto limit=go::Safety::limitsAt(limits,i);
            const double velocity=std::abs(double(after[i])-before[i])/(2*epsilon)*speed;
            const double return_peak=std::abs(double(after[i])-before[i])/(2*epsilon)*
                1.875*std::max(std::abs(lower),std::abs(upper))/return_s;
            if(q[i]<limit.q_min || q[i]>limit.q_max || velocity>limit.dq_max || return_peak>limit.dq_max)
                throw std::invalid_argument("pitch range/speed/return exceeds hardware joint limits");
        }
    }
}
} // namespace imgo2_pitch
