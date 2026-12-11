# MuJoCo Towing 航向保持 PD：A/B 对照（2026-12-09）

## 本轮结论

在当前分支 `imgo2_real`（`6651b49`，含 `towing_heading_hold.hpp`）上，用**生产部署类**做无头
MuJoCo 对照：开启航向保持 PD 明显优于上一版（`73c8d83`）不纠偏的行为。

- 12 s 直线牵引、0.5 m/s、5/10/15 kg、两种小车场景：不开 PD 的偏航误差 RMS
  **3.20–4.38°**、峰值 **6.51–8.44°**；开 PD 后 RMS **0.49–0.52°**、峰值 **0.91–1.03°**。
- 0.3 m/s 低速时差距更大：RMS **6.23° → 0.77°**、峰值 **13.51° → 1.31°**；
  横向最大偏移 **0.321 m → 0.071 m**。
- 0.8 m/s：RMS **1.23° → 0.41°**，峰值 **3.67° → 1.06°**。
- 所有 16 组均无跌倒、无 `wz` 限幅饱和；前进行程与不开 PD 相同或略高（5.18→5.23 m、
  7.52→7.58 m），没有用降速换航向的代价。
- 横向偏移在 0.5/0.8 m/s 下与不开 PD 同量级（约 0.12–0.23 m）；PD 只闭环 yaw，不闭环横向位置，
  这是预期行为。

因此：**这一版更好，建议保留**。但这是无头确定性回放，不是完整 `rl_sim_mujoco` GUI/FSM 运行，
带载、受扰回正与真机仍未验证。

![A/B 结果](towing_heading_hold_ab_2026-12-09.png)

## 运行对象与等价性

- 当前代码：`6651b496177da8f1edfe32bdc94552a355271b88`。
- 上一版：`73c8d832e4bdc36654120e31e80dd229aa7bb078`（不含航向保持）。
- 两版在 towing 部署路径上的**唯一行为差异**是 `RunPolicyStep` 是否用 PD 覆写
  `obs.commands[2]`；`Step` 为 CSV 新增的 `heading` 形参不影响推理。因此本轮的
  `hold=0` 就是上一版路径，`hold=1` 是当前版本。**没有单独编译 `73c8d83` 的二进制**：
  等价性依据是上面这段源码 diff，不是两次不同二进制的对照。
- 权重：PPO `policy.pt` sha256 前缀 `329e993a955a2d82`、towing `policy.pt`
  `a3037d336692bf01`；模型 `imgo2_description/mjcf/{scene_tow_compliant,scene_tow_inextensible}.xml`。

## 方法

无头 C++ 程序 [towing_heading_benchmark.cpp](../../imgo2_deploy/ros2_ws/scripts/towing_heading_benchmark.cpp)
直接使用部署库中的 `RL::InitTowing` / `RL::RunPolicyStep`（含
[towing_heading_hold.hpp](../../imgo2_deploy/ros2_ws/src/imgo2_deploy/library/core/rl_sdk/towing_heading_hold.hpp)）、
`MujocoMotorPd`（每物理步 PD）和 `MujocoFeedback`（电机 10 ms / IMU 0 ms 延迟）：

- 物理 0.5 ms、控制 5 ms、策略 20 ms；与 `rl_sim_mujoco` 的配置一致。
- 机器人以 `default_dof_pos` 站在地面上，先用 `fixed_kp/kd`（60/2）保持 2 s；
  之后进入 Towing，先 1 s 零指令，再给 `vx=0.5 m/s`（另测 0.3/0.8）共 12 s；`vy=0`。
- 不开 PD：`obs.commands[2]=0`（即上一版行为）；开 PD：`wz=clamp(1.5·wrap(yaw_ref−yaw)−0.3·gyro_z, ±0.8)`，
  `yaw_ref` 在进入 Towing 后第一拍锁定，与部署代码一致。
- 同一初态、同一噪声种子、同一指令时序；单线程，结果可复现。
- 指标：相对 `yaw_ref` 的 yaw 误差（解缠后）峰值/RMS/末值、横向最大偏移、前进行程、
  `wz` 限幅占比、跌倒。

**未覆盖**：Passive→GetUp 的 FSM 过渡、200 Hz 实时 IO 线程与 GUI、真实键盘/手柄进入时序、
受扰回正、真机；本机 `DISPLAY=:1` 的 GLX 建上下文失败（`rl_sim_mujoco` 打印
`could not create window`），所以没有跑交互式 `rl_sim_mujoco`。部署二进制本身的编译已通过
（`cmake --build ... --target rl_sdk rl_sim_mujoco`）。

## 结果

复现（本机）：

```bash
cd imgo2_deploy/ros2_ws
./scripts/build_towing_heading_benchmark.sh
# <scene> <hold 0|1> <csv> [cart_mass=10] [vx=0.5] [tow_s=12]
./cmake_build/bin/towing_heading_benchmark scene_tow_compliant 0 /tmp/nopd.csv 10 0.5 12
./cmake_build/bin/towing_heading_benchmark scene_tow_compliant 1 /tmp/pd.csv   10 0.5 12
```

命令：`towing_heading_benchmark <scene> <hold> <csv> <cart_mass> <vx> 12`。
表中 `PD` 列为 `hold=1`，`无` 为 `hold=0`；误差单位 deg，偏移/行程单位 m。

| 场景 | 质量 kg | vx | 版本 | yaw 峰值 | yaw RMS | yaw 末值 | 横向峰值 | 行程 | wz 饱和 | 跌倒 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| compliant | 5 | 0.5 | 无 | 6.95 | 3.62 | 6.95 | 0.098 | 5.18 | 0 | 否 |
| compliant | 5 | 0.5 | PD | 1.03 | 0.49 | 0.41 | 0.136 | 5.19 | 0 | 否 |
| compliant | 10 | 0.5 | 无 | 7.25 | 3.97 | 7.28 | 0.135 | 5.18 | 0 | 否 |
| compliant | 10 | 0.5 | PD | 0.96 | 0.50 | 0.58 | 0.121 | 5.23 | 0 | 否 |
| compliant | 15 | 0.5 | 无 | 6.64 | 3.23 | 6.66 | 0.081 | 5.19 | 0 | 否 |
| compliant | 15 | 0.5 | PD | 1.00 | 0.52 | 0.60 | 0.120 | 5.23 | 0 | 否 |
| inextensible | 5 | 0.5 | 无 | 8.44 | 4.38 | 8.46 | 0.169 | 5.14 | 0 | 否 |
| inextensible | 5 | 0.5 | PD | 0.97 | 0.49 | 0.45 | 0.132 | 5.19 | 0 | 否 |
| inextensible | 10 | 0.5 | 无 | 7.23 | 3.78 | 7.24 | 0.121 | 5.19 | 0 | 否 |
| inextensible | 10 | 0.5 | PD | 0.91 | 0.49 | 0.55 | 0.123 | 5.23 | 0 | 否 |
| inextensible | 15 | 0.5 | 无 | 6.51 | 3.20 | 6.53 | 0.076 | 5.19 | 0 | 否 |
| inextensible | 15 | 0.5 | PD | 1.01 | 0.52 | 0.54 | 0.118 | 5.23 | 0 | 否 |
| compliant | 10 | 0.3 | 无 | 13.51 | 6.23 | 13.52 | 0.321 | 3.01 | 0 | 否 |
| compliant | 10 | 0.3 | PD | 1.31 | 0.77 | 0.93 | 0.071 | 3.08 | 0 | 否 |
| compliant | 10 | 0.8 | 无 | 3.67 | 1.23 | −3.57 | 0.291 | 7.52 | 0 | 否 |
| compliant | 10 | 0.8 | PD | 1.06 | 0.41 | −0.83 | 0.233 | 7.58 | 0 | 否 |

10 kg compliant 的时程：不开 PD 的 yaw 误差从 4 s 起近似线性增长到约 7°；开 PD 的
误差在 ±1° 内，且 `wz` 指令只用到约 ±0.07 rad/s，远小于 ±0.8 的限幅（因此不存在
“靠顶到限幅硬拽”的情况）。

## 判读与限制

1. 结论只覆盖 **MuJoCo 的 towing 部署路径**；Gazebo、独立真机和普通 PPO 没有这层 PD，
   不在本轮范围内。
2. 本对照用确定性无头程序替代 FSM/GUI，验证的是“PD 逻辑 + 部署策略 + MuJoCo 物理”这一层；
   `rl_sim_mujoco` 的实时线程调度、GetUp 过渡、进入 Towing 瞬间的残余速度仍待交互式运行。
3. 只测了 12 s、单一策略版本；长时间（>1 min）漂移、不同地面摩擦/坡度、受扰回正、
   更重的带载工况未测。0.8 m/s 的基线末值为 −3.57°，说明漂移方向随速度变化，PD 仍把它
   压到 −0.83°，但这只是一次工况。
4. 横向位置没有被闭环；上表显示低速时横向也因航向改善而变小，但高速时与基线同量级，
   不应把“横向保持”归因于这层 PD。
5. 复现需要本机的 MuJoCo 3.2.7、libtorch 与 `cmake_build` 产物；程序不在 CMake 目标中，
   由 [build_towing_heading_benchmark.sh](../../imgo2_deploy/ros2_ws/scripts/build_towing_heading_benchmark.sh)
   复用 `compile_commands.json` 的 `rl_sdk` 编译/链接参数构建到
   `imgo2_deploy/ros2_ws/cmake_build/bin/towing_heading_benchmark`。原始 CSV 与 JSON 在
   `imgo2_deploy/logs/towing_heading_bench_20261209/`（被忽略，不入库），本目录只保留
   [汇总 JSON](towing_heading_hold_ab_2026-12-09.json) 和上图。

## 已确认 / 待确认

- 已确认：当前部署代码的航向保持 PD 在 MuJoCo 直线牵引中把 yaw 误差压到 ~0.5° RMS，
  明显优于不纠偏；无跌倒、无限幅饱和、前进行程不变差；`rl_sdk`/`rl_sim_mujoco` 编译通过。
- 待确认：交互式 `rl_sim_mujoco`（GUI/FSM/实时线程）进入 Towing 的实际启停与受扰回正；
  真机/带载长期漂移；0.3 m/s 低速下 PD 是否仍足够（本轮看是够的，但只 12 s）。
