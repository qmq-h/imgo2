# Gazebo GLX 创建失败排查（2026-12-07）

## 宿主机复核结论（20:09 重启后）

以下证据来自获授权的沙箱外只读检查，替代初步排查中对根因的未决判断。北京时间：

1. **11/18 11:05–11:07**：`unattended-upgrade` 安装 `6.8.0-149-generic` 内核与 headers。并非今天才更新内核。
2. **12/5 17:27**：上一轮启动实际使用 `6.8.0-149-generic`。
3. **12/5 18:02:47–18:03:40**：`unattended-upgrade` 将 NVIDIA 580 全套组件从 `580.178.04` 升级为 `580.196.07`。APT term.log 确认新版 DKMS 仅为 `6.8.0-149-generic` 构建并安装，更新了对应 initramfs；12/5 18:04 又清除了旧 firmware 包。
4. **12/7 19:32、20:03、20:05**：上一轮启动的内核日志直接记录 `gzserver` / `gzclient` 触发 `NVRM: API mismatch`，客户端库为 `580.196.07`，内存驻留内核模块仍为 `580.178.04`。这是最初 GLX 失败的已确认原因。
5. **12/7 20:09**：重启进入 `6.8.0-124-generic`。该内核没有 NVIDIA 模块，驱动未加载，当前显示 `:0` 使用 `llvmpipe` CPU 软件渲染。为何本次选择了 124 内核，系统日志不能证明，不能声称一定是用户手选或自动回退。

重启前日志原文（`journalctl -k -b -1`）：

```text
Dec 07 20:03:19 NVRM: API mismatch: the client 'gzserver'
NVRM: has the version 580.196.07, but this kernel module has
NVRM: the version 580.178.04.
```

| 宿主机只读检查 | 结果 |
|---|---|
| `uname -r` | `6.8.0-124-generic` |
| `modinfo -k 6.8.0-124-generic -F filename nvidia` | `Module nvidia not found` |
| `modinfo -k 6.8.0-149-generic -F filename nvidia` | `/lib/modules/6.8.0-149-generic/updates/dkms/nvidia.ko` |
| `modinfo -k 6.8.0-149-generic -F version nvidia` | `580.196.07` |
| `dkms status` | `nvidia/580.196.07, 6.8.0-149-generic, x86_64: installed` |
| `lsmod` / `/proc/driver/nvidia/version` | 无 NVIDIA GPU 驱动模块；版本文件不存在（仅有背光模块不能代表 GPU 驱动加载） |
| `nvidia-smi` | 无法与驱动通信 |
| `glxinfo -B` | `llvmpipe`、`Accelerated: no`，OpenGL 4.5 Mesa |
| `lspci -nnk -d 10de:` | NVIDIA 显卡仍可枚举，VGA 项没有 `Kernel driver in use` |
| `mokutil --sb-state` | Secure Boot disabled |
| `/boot/grub/grub.cfg` | 已有 `Ubuntu, with Linux 6.8.0-149-generic` 和 124 两套启动项 |

证据源：`/var/log/apt/history.log`、`history.log.2.gz`、`/var/log/apt/term.log`、`journalctl -k -b -1` / `-b`、两套内核的 `modinfo` 及 DKMS 状态。读取日志用 `/usr/bin/python3` 标准库 `gzip`，其余为系统命令。当前问题是两个连续阶段：先驱动库/模块版本不一致，再启动缺少模块的旧内核；没有证据指向项目策略或近期 launch 的运行行为修改（launch 工作区差异仅世界参数帮助文字）。

## 恢复建议与验收条件

优先在保存工作后由用户重启，从 GRUB 的 `Advanced options for Ubuntu` 选择 **`Ubuntu, with Linux 6.8.0-149-generic`**（普通模式）。该内核已存在新版模块，无需先重装整个驱动。启动后执行：

```bash
uname -r
nvidia-smi
glxinfo -B
```

验收：内核为 149，`nvidia-smi` 正常且驱动为 `580.196.07`，OpenGL 使用实际 GPU；再用原命令启动 Gazebo GUI 并检查是否还有新的 API mismatch。仅模块文件存在不能当作加载/GUI 已验证。若必须使用 124，需要为该内核构建、安装匹配的 NVIDIA 模块，另行执行系统修复；当前 headers 已安装。

[Ubuntu DKMS 文档](https://ubuntu.com/desktop/docs/en/latest/how-to/graphics/build-your-own-nvidia-modules-using-the-dkms-package/)说明驱动模块针对具体内核构建；[Ubuntu NVIDIA 排错](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/)也说明更新后库与已加载模块的版本冲突可由重启载入新模块解决。此处重启必须同时选到已有模块的内核。

已修复：排查文档由图形层猜测更新为有日志依据的驱动故障时间线。待修复／待确认：149 实际启动、驱动加载、硬件渲染和 Gazebo GUI；124 内核如继续使用需补模块。本轮只读检查系统，未重启、未安装/移除驱动、未改 GRUB、未启动仿真或硬件。

## 现象与判断

初步收到的 `gzserver`、`gzclient` 日志都报 `BadValue`，请求为 `X_GLXCreateContext`。仅这些日志不足以断定更底层原因；上文宿主机复核现已补齐。若 `spawn_entity` 随后等待或失败，应先恢复服务端，再判断是否还有独立的模型生成问题。

源码 `imgo2_deploy/ros2_ws/src/imgo2_deploy/launch/gazebo.launch.py` 中，`gui` 只控制 `gzclient`，`gzserver` 始终继承启动终端环境。因此只设 `gui:=false` 不能保证避开失效的 GLX。历史同类故障与取消 `DISPLAY` 的无头运行依据见 [链路记录第 9.4 节](gazebo_ros2_bringup_2026-09-17.md#94-复现这次测试的要点本机受限环境)。这份历史证据不等于本轮已复测成功。

## 本轮验证与限制

下表为重启前的初步受限 shell 探针，保留作历史，不能与上文重启后的宿主机状态混同。未使用 Python：

| 检查 | 实际结果 |
|---|---|
| 显示环境 | `DISPLAY=:1`、`XDG_SESSION_TYPE=x11`；`WAYLAND_DISPLAY` 为空 |
| GL 环境覆盖 | `LIBGL_ALWAYS_INDIRECT`、`LIBGL_ALWAYS_SOFTWARE`、`__GLX_VENDOR_LIBRARY_NAME` 均为空 |
| `timeout 12s glxinfo -B` | 退出码 255：`unable to open display :1` |
| `timeout 12s env LIBGL_ALWAYS_SOFTWARE=1 glxinfo -B` | 同样退出码 255，尚未进入渲染器验证阶段 |
| NVIDIA 查询 | `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader` 退出码 9，无法与驱动通信 |
| 设备节点 | 当前环境未见 `/dev/dri` |

当前探针比用户日志更早失败，不能声称已复现同一个 `BadValue`，也不能根据受限 shell 中的驱动/设备访问结果断定宿主机驱动损坏。还缺原报错终端中的相同探针、启动命令与运行环境（本地桌面/远程桌面/SSH/容器）。

## 处理候选

以下命令在已 source ROS 与项目安装环境的原终端执行；保留原命令所用的 `wname:=...` 等参数。

不需要窗口时，用单次命令取消显示变量：

```bash
env -u DISPLAY -u WAYLAND_DISPLAY ros2 launch imgo2_deploy gazebo.launch.py gui:=false
```

需要窗口时，先验证软件渲染能否创建上下文：

```bash
env LIBGL_ALWAYS_SOFTWARE=1 glxinfo -B
env LIBGL_ALWAYS_SOFTWARE=1 ros2 launch imgo2_deploy gazebo.launch.py
```

`LIBGL_ALWAYS_SOFTWARE` 的含义由 [Mesa 官方文档](https://docs.mesa3d.org/envvars.html)确认。此候选依赖可访问的 X 显示及可用 Mesa 软件渲染栈；它不会修复显示连接失败。若显示可连接但仍 GLX 失败，再检查驱动与 OpenGL 库加载来源。不要仅凭此日志重装驱动。

## 已修复与待修复／待确认

- 已修复：根 README 的排障说明补齐了无头模式仍会继承 `DISPLAY` 的遗漏；本轮无运行代码、驱动或显示设置修复。
- 待确认（初步状态，已由上文宿主机复核更新）：当时缺原报错终端 GLX 探针、驱动可见性及 GUI 实际启动；现在根因已确认，运行恢复仍待验收。
- 工作区已有大量未提交变更，本轮仅增量维护相关文档，未执行 pull、提交或推送，远端同步状态未核验。
- 文档核对：`/usr/bin/python3` 检查本轮相对引用均存在，根 README 核对日期为当天；`git ls-files -i -c --exclude-standard` 为空。全工作区 `git diff --check` 报既有 `docs/xiaoji_cmd/策略导出与ROS2仿真.md:131` 行尾空白，该文件本轮未修改。
