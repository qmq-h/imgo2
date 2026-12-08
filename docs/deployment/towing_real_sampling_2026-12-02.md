# 独立真机 Towing 与采样对齐

## 入口和权重

独立真机 `imgo2_deploy/real` 新增 Towing 模式，复用原 PPO 状态的目标交接、反馈检查、限幅和推理超时机制。上层使用 model_3000 的 v6 导出件，底层使用训练配对的 xiaoji PPO，CMake 从 ROS2 策略目录复制两份权重和配套底层 YAML。普通 PPO 模式继续使用独立真机自己的权重。按用户确认，ROS2 仿真和独立真机的 PPO/Towing 部署增益均为 Kp 25、Kd 0.8。预检在打开设备之前载入两个模型，执行 57→12 推理、读取 decoder 各输出并复位，再核对控制周期为 5 ms、策略周期为 20 ms。

- 编译后的离线入口为 `rl_real_imgo2 --check-policy --enable-towing`。
- 启动时显式使用 `--enable-towing --log`。键盘模式从稳定站姿按 `5` + Enter 进入 Towing，手柄模式用 evdev 的 `BTN_NORTH`。按 `1` 或原 PPO 按键切回 PPO，`0` 回站、`9` 趴下。进入策略模式时刷新推理代次并重置上层 GRU、底层动作历史和上一拍命令。

## 标称节拍和差异

| 链路 | 物理步或控制循环 | 上层和底层策略 | 反馈及增益 |
| --- | --- | --- | --- |
| Isaac Lab 训练 | 5 ms PhysX，每 4 步计算策略 | 20 ms，50 Hz | 标称 Kp/Kd 25/0.5，按训练配置随机化 |
| MuJoCo | 0.5 ms 物理步，5 ms 外层控制 | 20 ms，50 Hz | 名义 25/0.8，电机和 IMU 有各自的仿真反馈交付时刻，配置附加延迟为 10/0 ms |
| 独立真机 Towing | 5 ms 主控循环，异步读取各轴和 IMU | 20 ms，50 Hz | 25/0.8，继承真机的进出状态交接和硬件限幅。硬件实际反馈周期、延迟和抖动须从日志测量 |

上层按与训练相同的顺序组 57 维输入，包含上一拍送给底层的速度指令、上一拍上层动作、缩放角速度和重力、上一拍底层动作、相对关节角与缩放关节速度。12 维残差裁剪到 ±1，按髋 0.125、大腿及小腿 0.25 rad 加到冻结 PPO 目标上。部署使用操作者速度指令和限幅；训练中的地形、绳约束、脚本停车及车道保持场景属于实验环境。真机 Towing 的速度上限仍经过 `deployment.yaml` 限制。

本次调整只作用于部署配置。model_3000 的原训练标称 Kd 为 0.5，部署改为 0.8 后的带载响应待实测。

## 采样接口

- 真机 `--log` 保留名义 200 Hz 的 `robot.csv`，记录实际下发目标和硬件反馈。扩展的 `policy.csv` 每次消费到同一代次的新推理结果记录一行。保存实际送入的 45 维 PPO 输入和动作、57 维 towing 帧、12 维归一化残差、5 维 decoder 显式估计和 16 维 latent、合成目标，以及观测快照 / 推理完成的相对单调时标与各关节、IMU 的接收时标。用 `gen`、`sequence` 和控制 tick 对账。上层字段在普通 PPO 行留空。
- MuJoCo 的 towing YAML 可用 `collect_decoder_csv: true` 开启采样，`decoder_csv_every_n_steps: 1` 选每个成功的策略拍，默认间隔 10 相当于标称 5 Hz。记录同拍上层帧、动作、decoder 结果，以及选中的电机和 IMU 仿真源时刻。nominal `time_s` 只按策略步号计算，实际间隔用 `snapshot_sim_s` 等字段核对。
- decoder 的速度和力是估计量。与实际拖力、基座速度或小车位移做误差对照需要独立量测。采样时标有记录路径，实际频率、延迟和掉拍数量仍需实测。

## MuJoCo Towing 航向保持（2026-12-08）

按 `5` 进入 Towing 后，第一拍有效策略观测的机身 yaw 成为参考航向。以 50 Hz 用同拍四元数和机体系陀螺仪 z 轴速度计算 `wz = clamp(1.5 × wrap(yaw_ref − yaw) − 0.3 × gyro_z, −0.8, 0.8)`，单位为 rad/s，误差按最短角包裹。参数沿用 towing 测试台。该层接管 yaw 速度指令，`vx/vy` 仍由输入控制。冻结 PPO 使用当拍的修正值，Towing 上层按训练顺序读取上一拍真正送给 PPO 的命令。切出再进入 Towing 会重新锁定参考航向。

MuJoCo decoder CSV 新增 `yaw_ref_rad`、`yaw_rad`、`body_wz_rad_s` 和当拍 `ppo_wz_cmd_rad_s`，便于与上一拍的 `cmd_wz` 对账。Gazebo 和 MuJoCo 普通 PPO 不启用这层 PD。独立真机随后使用同一控制器。

Windows 下用 Zig 0.15.2 编译并运行独立控制器检查，初始锁定、跨 ±π、D 项、正负限幅、重入和无效反馈均通过。源码核对确认仅 MuJoCo 传入启用标志，修正命令先送 PPO 再成为上层的上一拍历史。

待确认：构建 MuJoCo 部署目标后，在两种带车场景核对启停、受扰回正、长时间偏航误差和饱和情况。

## 独立真机 Towing 航向保持（2026-12-08）

真机 Towing 直接使用已对齐的同一帧 IMU 四元数（wxyz，机体到世界）与机体系陀螺仪 Z 轴，从四元数提取 yaw。首次有效推理锁定参考航向，退出再进入时和 GRU、动作历史一起清零并重新锁定。每 20 ms 运行与 MuJoCo 同一份 PD，Kp 1.5、Kd 0.3，输出限幅 ±0.8 rad/s。送给底层 PPO 的 yaw 速度由 PD 生成，前进、横移仍由输入控制。上层读上一拍实际送给 PPO 的命令。该功能随真机 `--enable-towing` 后的 Towing 状态生效，普通真机 PPO 维持操作者的偏航指令。

真机 `policy.csv` 同拍附加 `yaw_ref_rad`、`yaw_rad`、`body_wz_rad_s` 和 `ppo_wz_cmd_rad_s`，字段名与 MuJoCo 一致，普通 PPO 行的这四列留空。Windows 上的 Zig 0.15.2 将真机 runner 和入口交叉编译为 Linux 对象；用原生日志器验证了 190 列 CSV、普通 PPO 行留空、跨 ±π、复位、限幅和无效四元数拒绝。真机带载、IMU 长时间偏航漂移、实际闭环时序和 Linux 部署链接仍待验证。

## MuJoCo 小车

已有 `scene_tow_compliant` 和 `scene_tow_inextensible`。两种都包含四个被动轮、车斗、可变配重和单向绳约束。当前 C++ 场景入口的总质量范围为 5–15 kg，例如 `rl_sim_mujoco imgo2 scene_tow_compliant --cart-mass 5`。Isaac Lab 归档评测覆盖的 20–30 kg 超出该场景入口当前配置。

## 验证

- 12 轴部署增益核对通过，真机 Towing 打包读取同一份配套 PPO 配置。冻结策略契约测试 27 通过、2 跳过。

- Zig 0.15.2 在 Windows 交叉编译了 Linux 的真机入口、FSM、FSM 回归、手柄、日志器和 LibTorch 策略 runner 的对象文件。用 Windows 原生 C++ 日志器实际写了 PPO 和 Towing 样本，CSV 186 列、代次内序号、接收时标、残差和 latent 字段核对通过。
- 小车静态约束和机器人 MuJoCo/Gazebo 几何对照通过。MuJoCo 3.2.7 Python 重新加载两种绳场景，分别按 C++ 配重公式设为 5 和 15 kg，各推进 20 个物理步，状态有限且无 warning。该检查未运行策略。
- 本轮没有运行真实硬件。Linux 完整链接及 CTest、生产 LibTorch 加载、MuJoCo C++ FSM 模式切换及真机采样频率仍待实测。
