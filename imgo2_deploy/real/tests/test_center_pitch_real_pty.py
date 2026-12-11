"""Production main + 4 PTY buses + PTY IMU + fake evdev FIFO; no real devices."""
import math
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pty_helpers import START_Q, control_is_zero, crc16, reply, target_q

exe, policy, config = sys.argv[1:]
pairs = [pty.openpty() for _ in range(5)]
stop = threading.Event()
frames = [[] for _ in range(4)]
errors = []
proc = None


def motors():
    pending = [b'' for _ in range(4)]
    positions = [dict(START_Q) for _ in range(4)]
    while not stop.is_set():
        for master in select.select([p[0] for p in pairs[:4]], [], [], .01)[0]:
            bus = [p[0] for p in pairs[:4]].index(master)
            pending[bus] += os.read(master, 65536)
            while len(pending[bus]) >= 17:
                frame, pending[bus] = pending[bus][:17], pending[bus][17:]
                if crc16(frame[:15]) != int.from_bytes(frame[15:], 'little'):
                    errors.append('CRC')
                frames[bus].append((time.monotonic(), frame))
                mid = frame[2] & 15
                if not control_is_zero(frame):
                    positions[bus][mid] = target_q(frame)
                data = bytearray(reply(mid))
                data[7:11] = struct.pack('<i', round(positions[bus][mid]*6.33/(2*math.pi)*32768))
                data[5:7] = b'\0\0'
                data[14:16] = struct.pack('<H', crc16(data[:14]))
                os.write(master, data)


def imu():
    payload = bytes([0x41, 16])+struct.pack('<iiii', 1000000, 0, 0, 0)
    payload += bytes([0x20, 12])+struct.pack('<iii', 0, 0, 0)
    body = struct.pack('<HB', 1, len(payload))+payload
    a = b = 0
    for x in body:
        a = (a+x) & 255
        b = (b+a) & 255
    while not stop.is_set():
        os.write(pairs[4][0], b'YS'+body+bytes([a, b]))
        stop.wait(.01)


threads = [threading.Thread(target=fn) for fn in (motors, imu)]
for thread in threads:
    thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='center_pitch_real_pty_') as tmp:
        root = Path(tmp)
        text = Path(config).read_text()
        import re
        for field, value in [('stand_s', '.2'), ('settle_s', '.05')]:
            text = re.sub(rf'(?m)^(  {field}:).*', rf'\1 {value}', text)
        conf = root/'deployment.yaml'
        conf.write_text(text)
        fifo = root/'pad'
        os.mkfifo(fifo)
        writer = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        env = dict(os.environ)
        env['GO_RL_TEST_DEVICES'] = ','.join(os.ttyname(p[1]) for p in pairs[:4])
        env['GO_RL_TEST_IMU'] = os.ttyname(pairs[4][1])
        proc = subprocess.Popen([exe, '--policy-dir', policy, '--config', str(conf),
                                 '--controller-device', str(fifo)], cwd=tmp, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        output = bytearray()

        def pump(seconds):
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                if select.select([proc.stdout], [], [], .01)[0]:
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    output.extend(chunk)

        def wait(token, offset=0, timeout=4):
            end = time.monotonic()+timeout
            while time.monotonic() < end:
                pump(.02)
                if token.encode() in output[offset:]:
                    return
                assert proc.poll() is None, output.decode(errors='replace')
            raise AssertionError((token, output.decode(errors='replace')))

        def event(kind, code, value):
            os.write(writer, struct.pack('llHHi', 0, 0, kind, code, value))

        def button(code):
            event(1, code, 1)
            event(1, code, 0)

        wait('初始保持')
        button(304)  # A
        wait('状态: StandHold')
        pump(.1)
        button(307)  # X
        wait('状态: PitchCentered')
        begin = time.monotonic()
        event(3, 3, 18000)  # ABS_RX, positive right
        pump(.5)
        event(3, 3, 0)
        pump(.1)
        for bus in frames:
            knees = [target_q(f) for t, f in bus if t > begin+.05 and f[2] & 15 == 2]
            assert knees and max(knees)-min(knees) > .01, 'knee did not move'
        offset = len(output)
        button(308)  # Y must be refused in Pitch
        wait('不能进 PPO', offset)
        assert b'\xe7\x8a\xb6\xe6\x80\x81: PPO' not in output
        offset = len(output)
        start = time.monotonic()
        button(307)  # X again
        wait('状态: PitchReturn', offset)
        button(308)
        wait('不能进 PPO', offset)
        wait('状态: StandHold', offset)
        assert .85 < time.monotonic()-start < 1.7
        pump(.12)
        button(308)
        wait('状态: PPO', offset)
        pump(.08)
        assert b'Fault:' not in output and not errors, (output, errors)
        proc.send_signal(signal.SIGINT)
        rest, _ = proc.communicate(timeout=4)
        output.extend(rest)
        assert proc.returncode == 0, output.decode(errors='replace')
        os.close(writer)
        print('Production main PTY: A -> StandHold -> X/PitchCentered -> stick/knees -> Y rejected -> X/1s return -> Y/PPO passed')
finally:
    if proc and proc.poll() is None:
        proc.kill()
        proc.communicate()
    stop.set()
    for thread in threads:
        thread.join(timeout=2)
    for pair in pairs:
        for fd in pair:
            os.close(fd)
