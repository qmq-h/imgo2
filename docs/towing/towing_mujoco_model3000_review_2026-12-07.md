# `imgo2_real`：`model_3000.pt` 的 MuJoCo sim2sim 排查（2026-12-07）

> 同日更新：云端提交 `73c8d83` 已接入按键 `5` 和 `model_3000` 的导出件，取代下文对 `386a670` 的状态判断。Ubuntu 22.04 / GNU 11.4 下用 MuJoCo 3.2.7、CPU LibTorch 2.3.0 成功生成 `imgo2_deploy/ros2_ws/cmake_build/bin/rl_sim_mujoco`，动态库解析正常。云端 `towing/policy.pt` 通过部署库加载、32 帧输出及重置对照（误差分别为 `1.79e-7` 和 `5.96e-8`）。构建参数与下文一致，`-B` 使用 `imgo2_deploy/ros2_ws/cmake_build`。GUI、带载闭环和真机未验证。README 按用户要求与云端保持一致。

## 现状

核对分支 `imgo2_real@386a670`（与已 fetch 的 `origin/imgo2_real` 一致）。[towing/model_3000.pt](../../imgo2_deploy/ros2_ws/policy/imgo2/towing/model_3000.pt) 是上层训练 checkpoint，SHA256 `42d704bfa44464a298face5c5434dc2e306e3fad93de051ddc9b43af7328672b`。11 月 29 日的[六档评测](towing_xiaoji_ppo_m3000_6mass_2026-11-29.md) 使用同一上层权重及冻结的 `ppo/policy.pt`（SHA256 `329e993a955a2d8235ab1841b20347523ddd4d6fe1b12a50c8d61a0d7a2c4173`），运行于 Isaac Lab。

本分支可以运行 MuJoCo 底层 PPO 带车基线，不能直接回放这个上层 checkpoint。[MuJoCo 入口](../../imgo2_deploy/ros2_ws/src/imgo2_deploy/src/rl_sim_mujoco.cpp) 的场景名和质量参数只选择物理场景；每个控制周期只有一个 `Forward()`，然后以 `ComputeOutput()` 生成关节目标。[FSM 工厂](../../imgo2_deploy/ros2_ws/src/imgo2_deploy/fsm_robot/fsm_imgo2.hpp) 注册了 PPO、HIM-Loco、AMP，没有 towing 状态。`towing/` 没有部署配置。导出件也不能替换底层 `ppo/policy.pt`：两个网络的输入、输出和调用角色不同。

补查分支来源：GitHub 上的 `imgo2_real` 和 `xiaoji/imgo2_real` 分别与本机已取回的 `386a670` 和 `1d847b7` 相同。检查已取回分支的 MuJoCo 源码与测试入口，未找到加载 `model_3000` 或其上层导出件的测试。`xiaoji/imgo2_real` 的 `towing/policy.pt` 哈希前缀为 `a4d800a26c1d1a50…`，与 2026-09-25 归档的 `model_2000` 训练权重一致。当前分支新增 `model_3000.pt` 的提交 `7507902` 只归档权重和文档。已知确实加载 `model_3000` 的测试命令见[六档评测复现](towing_xiaoji_ppo_m3000_6mass_2026-11-29.md#4-复现)，使用 Isaac Lab 的 `play_towing_test.py --upper-checkpoint`。如果另有 MuJoCo 专用测试，需要测试者提供实际运行命令与工作目录，以及对应分支、提交或独立脚本位置来核对。

仅对 `imgo2_real@386a670` 补查数字键 `5`：`RL::KeyboardInterface()` 会把终端输入的字符 `5` 转为 `Input::Keyboard::Num5`，该枚举在状态转换、MuJoCo 控制和其他运行代码中没有消费方。`1/2/3` 仍分别进入 PPO/HIM-Loco/AMP。拖曳场景由启动参数选择，`--cart-mass 5` 只是把总质量设为 5 kg。GitHub 比较确认该分支与本机提交一致。如果「序号 5」指另一个菜单或测试清单，需取得对应的启动命令或条目才能定位。本项为源码核对，未实测 GUI 按键。

## 本机验证与复现

工作区已有 MuJoCo 3.2.7、部署 CPU LibTorch 2.3.0 及编译依赖。以下从仓库根运行。CMake 使用独立构建目录，绕开 ROS/Gazebo 和真机目标。

```bash
ws=imgo2_deploy/ros2_ws
build=$(mktemp -d /tmp/imgo2-mj-build-XXXXXX)
cmake -S "$ws/src/imgo2_deploy" -B "$build" \
  -DUSE_CMAKE=ON -DUSE_MUJOCO=ON -DBUILD_REAL_IMGO2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target rl_sim_mujoco test_mujoco_motor_pd test_mujoco_feedback -j2
ctest --test-dir "$build" -R '^mujoco_' --output-on-failure
/usr/bin/python3 imgo2_rl/scripts/tools/check_towing_mjcf.py
```

- `rl_sim_mujoco` 编译通过，`mujoco_motor_pd` 和 `mujoco_feedback` 两项测试通过。静态 MJCF 契约通过。其成功提示沿用了旧版本的「整车缩放」说法，当前 GUI 入口只改车斗中压载块的质量和惯量，车斗与四轮保持不变。`cart.xml` 的原始场景总质量是 3 kg，`rl_sim_mujoco` 带车入口默认调至 10 kg，允许 5–15 kg。
- 已用下方 CPU 导出命令生成 v6 的 `policy.pt`。本机 `env_isaaclab/bin/python` 为 Python 3.11.15、PyTorch 2.7.0+cu128。独立导出曾提示没有 `pxr`，随后用现有默认网络规格严格加载 checkpoint，并通过导出后的有限值检查。用 `torch.Generator().manual_seed(3000)` 连续生成 32 帧受控输入，与 [UpperPolicyRuntime](../../imgo2_rl/scripts/towing/upper_policy_runtime.py) 的确定性推理逐拍比较，Python TorchScript 最大绝对误差 `0`。同一组帧用部署 CPU LibTorch 的 `torch::jit::load`、`forward()`、`get_method("reset")({})` 实载，最大误差 `1.79e-7`，重置后首帧误差 `5.96e-8`。该探针没有进入 GUI 或闭环控制。

```bash
export_dir=$(mktemp -d /tmp/imgo2-towing-export-XXXXXX)
# 本机 Python 路径为示例。其它机器用能导入 isaaclab.app 和 torch 的 Python。
~/miniconda3/envs/env_isaaclab/bin/python imgo2_rl/scripts/rl_lab/towing/play.py \
  --headless --export --checkpoint "$ws/policy/imgo2/towing/model_3000.pt" \
  --export-dir "$export_dir"
```

底层基线通过仓库现有 [headless benchmark](../../imgo2_rl/scripts/tools/eval_mujoco_policies.py) 运行。它用确定的仿真时间、部署 PD 和反馈适配器，运行 `2 s` 站稳、`3 s` 零指令 PPO、`10 s` 的 `0.5 m/s` 前进指令，配置为 `Kp/Kd=25/0.5`、马达/IMU 额外反馈延迟 `10/0 ms`。无车、弹性绳与低弹性绳两个带车场景均完成 2000 条控制采样，未触发基准脚本的倾角或低机身中止。末 5 秒机体系平均前向速度分别为 **0.502、0.393、0.393 m/s**。两次 10 kg 工况由同一 benchmark 直接读取临时场景副本，按 C++ 入口的公式设压载块为 9 kg、对角惯量各 0.135 kg·m²，原 MJCF 未改。该基准未采集小车状态、绳张力或停车指标。

```bash
bench_dir=$(mktemp -d /tmp/imgo2-ppo-bench-XXXXXX)
python3 imgo2_rl/scripts/tools/eval_mujoco_policies.py \
  --output "$bench_dir" --policies policy.pt --cases forward05 --seconds 10
# 可把 benchmark 的第一个位置参数换为另一份 MJCF 场景。
"$bench_dir/benchmark" imgo2_description/mjcf/scene_tow_compliant.xml \
  "$ws/policy/imgo2/ppo/policy.pt" "$ws/policy/imgo2/base.yaml" \
  "$ws/policy/imgo2/ppo/config.yaml" "$bench_dir/compliant_3kg.csv" 0.5 0 0 10
```

有可用显示的终端可运行 `"$build/bin/rl_sim_mujoco" imgo2 scene_tow_compliant --cart-mass 10`，也可换 `scene_tow_inextensible`。在启动终端按 `0` 起身、`1` 切到 PPO、`W` 每次增加 0.1 m/s、空格清零。本会话无法连接显示 `:1`，未验证 GUI 调度和按键。

## 上层接入与完成条件

1. 优先在 MuJoCo 无头 benchmark 增加可选的第二个策略。保留对应的 45→12 冻结 PPO，并按 [Isaac Lab 测试台](../../imgo2_rl/scripts/towing/play_towing_test.py) 的顺序每 20 ms 组装上层 57 维帧：上一拍底层指令（3）、上一拍上层裁剪动作（12）、机体系角速度 ×0.25（3）、投影重力（3）、上一拍底层裁剪动作（12）、相对默认姿态关节位置（12）、关节速度 ×0.05（12）。启动或 reset 时清两套 GRU hidden、上一拍动作和缓存指令。
2. 按策略关节顺序，将 v6 的 12 维归一化残差乘 `action_scale`（髋 0.125，大腿/小腿 0.25），再叠到同一拍底层 PPO 生成的关节位置目标，统一送入 MuJoCo PD。两层均为 50 Hz。保留独立的底层和上层动作历史，v6 没有速度偏移头。
3. 用平地、10 kg、0.5 m/s 的「站稳 → 牵引 → 置零」做关/开上层 A/B。至少记录机器人/车速度、位姿、关节目标与残差、绳长/张力、停车间隙和碰撞。上层策略的 MuJoCo 闭环尚未完成。当前两个场景是固定 0.8 m 绳长的平地单边约束，缺少刚体连杆和 11 月 Isaac Lab 网格的坡道、波浪、减速带；20–30 kg 也超出入口的质量范围。需要匹配控制、初始绳长和载荷，再将结果与对应 Isaac Lab 工况比较。Gazebo 小车链路另待接入。

本轮修正 README 的构建路径、PPO 权重说明及 TOW-05 状态，未改运行代码或部署权重。重新 `git pull --ff-only` 受当前 `.git/FETCH_HEAD` 只读限制，结果基于用户已经 fetch 的版本。
