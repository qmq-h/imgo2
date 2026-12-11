#include "input/controller_input.h"

#include <fcntl.h>
#include <linux/input.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <iostream>
#include <string>

namespace {
bool writeEvent(int fd,int type,int code,int value) {
    input_event event{};
    event.type=static_cast<__u16>(type);
    event.code=static_cast<__u16>(code);
    event.value=value;
    return ::write(fd,&event,sizeof event)==static_cast<ssize_t>(sizeof event);
}
}

int main() {
    const std::string path="/tmp/imgo2_controller_lt_test.fifo";
    ::unlink(path.c_str());
    if(::mkfifo(path.c_str(),0666)!=0) {
        std::cerr<<"mkfifo: "<<std::strerror(errno)<<'\n';
        return 1;
    }
    imgo2_input::ControllerInput input;
    std::string error;
    if(!input.open(path,0.08f,error)) {
        std::cerr<<"open: "<<error<<'\n';
        return 1;
    }
    const int writer=::open(path.c_str(),O_WRONLY|O_NONBLOCK);
    if(writer<0) {
        std::cerr<<"writer: "<<std::strerror(errno)<<'\n';
        return 1;
    }
    int failures=0;
    auto poll=[&](bool expected) {
        imgo2_input::GamepadCommand command;
        const auto status=input.poll(command);
        if(status!=imgo2_input::ControllerPoll::Ok || !command.connected) {
            std::cerr<<"poll failed\n";
            ++failures;
            return;
        }
        if(command.toggle_capture!=expected) {
            std::cerr<<"toggle_capture="<<command.toggle_capture
                     <<" expected="<<expected<<'\n';
            ++failures;
        }
    };
    // Analog left trigger: rest -> press edge -> held -> release -> press.
    writeEvent(writer,EV_ABS,ABS_Z,0);     poll(false);
    writeEvent(writer,EV_ABS,ABS_Z,255);   poll(true);
    poll(false);                            // held, no repeat
    writeEvent(writer,EV_ABS,ABS_Z,0);     poll(false);
    writeEvent(writer,EV_ABS,ABS_Z,255);   poll(true);
    poll(false);                            // held, no repeat
    writeEvent(writer,EV_ABS,ABS_Z,0);     poll(false);
    // Digital BTN_TL2 trigger: press edge -> held -> release -> press.
    writeEvent(writer,EV_KEY,BTN_TL2,1);   poll(true);
    poll(false);                            // held, no repeat
    writeEvent(writer,EV_KEY,BTN_TL2,0);   poll(false);
    writeEvent(writer,EV_KEY,BTN_TL2,1);   poll(true);
    ::close(writer);
    input.close();
    ::unlink(path.c_str());
    if(failures) {
        std::cerr<<"controller_input: "<<failures<<" failure(s)\n";
        return 1;
    }
    std::cout<<"controller_input: left trigger edge OK\n";
    return 0;
}
