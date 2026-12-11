#include "apps/center_pitch_check.h"
int main(int argc,char** argv) {
    if(argc!=3 && argc!=4) return 2;
    const auto p=imgo2_sdk::PolicyConfig::load(argv[1]);
    const auto d=imgo2_sdk::DeploymentConfig::load(argv[2]);
    const go::MotorConfig motors;
    const imgo2_sdk::RobotAdapter adapter(d.policy_to_hardware);
    return go_app::runCenteredPitchCheck(d,p,motors,adapter,argc==4?argv[3]:nullptr);
}
