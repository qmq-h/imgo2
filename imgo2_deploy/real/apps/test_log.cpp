#include "test_log.h"
#include <filesystem>
#include <iomanip>
namespace go_app {
namespace {
const char* kAxisNames[test_log_axes]={
    "FL_hip","FL_thigh","FL_shank",
    "FR_hip","FR_thigh","FR_shank",
    "BL_hip","BL_thigh","BL_shank",
    "BR_hip","BR_thigh","BR_shank",
};
template <typename T>
void writeHeader(std::ostream& out,const char* name,const std::array<T,test_log_axes>&) {
    for(std::size_t i=0;i<test_log_axes;++i) out<<','<<name<<'_'<<kAxisNames[i];
}
void writePolicyHeader(std::ostream& out,const char* name) {
    for(std::size_t i=0;i<test_log_axes;++i) out<<','<<name<<'_'<<"p"<<i;
}
}
bool TestLog::open(const std::string& leg,const std::string& joint,
                   const std::string& directory,const std::string& date,std::string& error) {
    close();
    try {
        std::filesystem::create_directories(directory);
    } catch(const std::exception& e) {
        error=std::string("create test-log directory: ")+e.what();
        return false;
    }
    path_=directory+"/"+leg+"-"+joint+"-"+date+".log";
    out_.open(path_,std::ios::out|std::ios::trunc);
    if(!out_) {error="open "+path_;return false;}
    out_<<"t_mono_ms,send_mono_ms,recv_mono_ms,leg,joint";
    writeHeader(out_,"q_set",std::array<float,test_log_axes>{});
    writeHeader(out_,"dq_set",std::array<float,test_log_axes>{});
    writeHeader(out_,"tau_set",std::array<float,test_log_axes>{});
    writeHeader(out_,"q_act",std::array<float,test_log_axes>{});
    writeHeader(out_,"dq_act",std::array<float,test_log_axes>{});
    writeHeader(out_,"tau_act",std::array<float,test_log_axes>{});
    writeHeader(out_,"kp",std::array<float,test_log_axes>{});
    writeHeader(out_,"kd",std::array<float,test_log_axes>{});
    writePolicyHeader(out_,"conv_q");
    writePolicyHeader(out_,"conv_dq");
    writeHeader(out_,"recv_ms",std::array<double,test_log_axes>{});
    out_<<'\n';
    out_<<std::fixed<<std::setprecision(6);
    out_.flush();
    return true;
}
void TestLog::write(const TestLogSample& s) {
    if(!out_.is_open()) return;
    out_<<s.t_mono_ms<<','<<s.send_mono_ms<<','<<s.recv_mono_ms<<','
        <<s.leg<<','<<s.joint;
    for(float v:s.q_set) out_<<','<<v;
    for(float v:s.dq_set) out_<<','<<v;
    for(float v:s.tau_set) out_<<','<<v;
    for(float v:s.q_act) out_<<','<<v;
    for(float v:s.dq_act) out_<<','<<v;
    for(float v:s.tau_act) out_<<','<<v;
    for(float v:s.kp) out_<<','<<v;
    for(float v:s.kd) out_<<','<<v;
    for(float v:s.conv_q) out_<<','<<v;
    for(float v:s.conv_dq) out_<<','<<v;
    for(double v:s.recv_ms) out_<<','<<v;
    out_<<'\n';
}
void TestLog::close() {
    if(out_.is_open()) {out_.flush();out_.close();}
}
}
