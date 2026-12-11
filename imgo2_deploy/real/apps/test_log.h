#pragma once
#include <array>
#include <cstddef>
#include <fstream>
#include <string>
namespace go_app {
constexpr std::size_t test_log_axes=12;
// One full 12-axis control tick. q/dq/tau/kp/kd are hardware order; sdk_* is the
// raw motor feedback in hardware order; conv_* is the adapter's policy-order
// conversion; recv_ms is each motor's feedback receive timestamp.
struct TestLogSample {
    double t_mono_ms=0,send_mono_ms=0,recv_mono_ms=0;
    std::string leg,joint;
    std::array<float,test_log_axes> q_set{},dq_set{},tau_set{};
    std::array<float,test_log_axes> q_act{},dq_act{},tau_act{};
    std::array<float,test_log_axes> kp{},kd{};
    std::array<float,test_log_axes> conv_q{},conv_dq{};
    std::array<double,test_log_axes> recv_ms{};
};
// Separate CSV for GO_TEST capture groups: one row per control tick, all 12 axes.
// The file name is <leg>-<joint>-<date>.log; the content is CSV with a clear header.
class TestLog {
public:
    TestLog()=default;
    ~TestLog() {close();}
    TestLog(const TestLog&)=delete;
    TestLog& operator=(const TestLog&)=delete;
    bool open(const std::string& leg,const std::string& joint,
              const std::string& directory,const std::string& date,std::string& error);
    bool enabled() const {return out_.is_open();}
    const std::string& path() const {return path_;}
    void write(const TestLogSample& sample);
    void close();
private:
    std::ofstream out_;
    std::string path_;
};
}
