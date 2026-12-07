# Towing model_3000 接入 ROS2/MuJoCo

2026-12-02 本地 `imgo2_real` 快进至远端 `386a670`，保留原工作区改动。远端带来了 [model_3000 评测](../towing/towing_xiaoji_ppo_m3000_6mass_2026-11-29.md)和原训练 checkpoint。现有本地 ROS2 工作区已经有 `RLFSMStateTowing` 和 `TowingPolicy`，同一状态可复用 v6 的新权重。上层每 20 ms 接收 57 维帧，输出 12 维关节残差，依次裁剪、缩放并叠加到冻结 PPO 关节目标。进入状态时重置两路历史和 GRU。

## 导出和配置

- 源 checkpoint 为 towing 目录的 `model_3000.pt`，SHA256 `42d704bfa44464a298face5c5434dc2e306e3fad93de051ddc9b43af7328672b`，第 3000 轮，v6 / 57 帧 / 5 显式估计 / 16 latent。
- 用仓库的 towing `play.py --headless --export` 生成 `imgo2_deploy/ros2_ws/policy/imgo2/towing/policy.pt`。导出处理移到 Isaac Lab 导入之前，在仅装有 PyTorch 与 NumPy 的 CPU 环境中可执行。此次导出 SHA256 为 `a3037d336692bf01227cf797cea888171d72aff071264aee24067883b543649f`。
- 本地 towing 的 `config.yaml` 已指向这份 TorchScript。冻结底层继续从并列的 `ppo/policy.pt` 加载，SHA256 `329e993a955a2d8235ab1841b20347523ddd4d6fe1b12a50c8d61a0d7a2c4173`，与训练和评测归档一致。

从仓库根重导的入口：

```bash
python imgo2_rl/scripts/rl_lab/towing/play.py --headless --export \
  --checkpoint imgo2_deploy/ros2_ws/policy/imgo2/towing/model_3000.pt \
  --export-dir imgo2_deploy/ros2_ws/policy/imgo2/towing
```

MuJoCo 构建后可用 `rl_sim_mujoco imgo2 scene_tow_compliant --cart-mass 5`。本地 ROS2 FSM 按 `0` 站起，站稳后按 `5` 进入 towing，按 `1` 切回 PPO。此前的 v6 FSM 和解码日志实现保留在本地工作区。

## 已验证和待确认

Windows Python 3.11、PyTorch 2.7.1 CPU、NumPy 1.26.4 下成功导出并重载。用实际底层 PPO 和两份上层实现对同一 48 拍输入逐拍比较，归一化关节残差、显式估计、latent、叠加后的关节目标最大绝对差均为 0。重置两套 GRU 后整段重放也逐值一致。冻结策略与上层策略测试共 58 项，56 通过、2 跳过，入口回归用子进程实际调用 `play.py` 导出。

本机缺 ROS2/MuJoCo C++ 构建环境。生产 LibTorch 2.3.0 的加载、C++ 多拍数值对照和 MuJoCo 模式切换仍待验证。本轮未启动训练、仿真或真机。

独立真机入口的后续移植、验证状态和采样契约见 [独立真机 Towing 与采样对齐](towing_real_sampling_2026-12-02.md)。
