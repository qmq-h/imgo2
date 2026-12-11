"""Drive the real fsm_check main via keyboard and fake evdev; no hardware."""
import fcntl
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time

exe, policy, config = sys.argv[1:]
ansi = re.compile(rb'\x1b\[[0-9;?]*[A-Za-z]')


def scenario(gamepad):
    with tempfile.TemporaryDirectory(prefix="imgo2_pitch_app_") as tmp:
        root = Path(tmp)
        text = Path(config).read_text()
        # Keep source input_source=2 even for keyboard, exercising --keyboard.
        for field, value in (("stand_s", ".2"), ("settle_s", ".05")):
            text = re.sub(rf"(?m)^(  {field}:).*", rf"\1 {value}", text)
        (root/"deployment.yaml").write_text(text)
        fifo = root/"pad"
        os.mkfifo(fifo)
        writer = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 110, 0, 0))
        args = [exe, "--policy-dir", policy, "--config", str(root/"deployment.yaml")]
        args += ["--controller-device", str(fifo)] if gamepad else ["--keyboard"]
        proc = subprocess.Popen(args, stdin=slave, stdout=slave, stderr=slave, cwd=tmp)
        data = bytearray()

        def pump(seconds):
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                if select.select([master], [], [], .01)[0]:
                    data.extend(os.read(master, 65536))

        def output():
            return ansi.sub(b"", data).replace(b"\r", b"").decode(errors="replace")

        def wait(token, offset=0, timeout=3):
            end = time.monotonic()+timeout
            while time.monotonic() < end:
                pump(.02)
                if token in output()[offset:]:
                    return
                assert proc.poll() is None, output()[-3000:]
            raise AssertionError((token, output()[-3500:]))

        def event(kind, code, value):
            os.write(writer, struct.pack("llHHi", 0, 0, kind, code, value))

        def command(key, code):
            if gamepad:
                event(1, code, 1)
                event(1, code, 0)
            else:
                os.write(master, key.encode())

        try:
            wait("State: InitialHold |")
            command("0\n", 304)  # A
            wait("State: StandHold |")
            pump(.12)
            command("3\n", 307)  # X
            wait("State: PitchCentered |")
            if gamepad:
                event(3, 3, 18000)  # ABS_RX positive
            else:
                os.write(master, b"d")
            pump(.4)
            angles = re.findall(r"Pitch target\(deg\): ([\d.+-]+)", output())
            assert angles and float(angles[-1])>2.0, output()[-3000:]
            offset = len(output())
            command("1\n", 308)  # Y is forbidden here.
            wait("不能进 PPO", offset)
            assert "State: PPO |" not in output()
            if gamepad:
                event(3, 3, 0)
            else:
                os.write(master, b" ")
            pump(.15)
            angle_before = float(re.findall(r"Pitch target\(deg\): ([\d.+-]+)", output())[-1])
            pump(.2)
            angle_after = float(re.findall(r"Pitch target\(deg\): ([\d.+-]+)", output())[-1])
            assert angle_before == angle_after, (angle_before, angle_after)
            offset = len(output())
            started = time.monotonic()
            command("3\n", 307)
            wait("State: PitchReturn |", offset)
            command("1\n", 308)
            wait("不能进 PPO", offset)
            wait("State: StandHold |", offset)
            assert .85 < time.monotonic()-started < 1.6
            assert "State: PPO |" not in output()
            pump(.15)
            command("1\n", 308)
            wait("State: PPO |", offset)
            assert "State: Fault |" not in output()
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=3)
            assert proc.returncode == 0
            print("fsm_check Pitch/X/right-axis/hold/1s-return/PPO gate:", "evdev FIFO" if gamepad else "--keyboard")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)
            os.close(slave)
            os.close(writer)


scenario(False)
scenario(True)
