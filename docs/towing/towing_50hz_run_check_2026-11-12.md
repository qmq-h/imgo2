# 50 Hz 上层训练状态核对（2026-11-12）

- Git 已从 `a58d49e` 快进到 `406322a`。新提交 `1b23c84` 和 `406322a` 分别记录旧权重评测和速度残差实验计划，50 Hz 配置来自 `9a04369`。
- 源码中 `upper_env_cfg.py` 设置上层和冻结底层的控制周期均为 0.02 s，物理步 0.005 s、`decimation=4`。`play_towing_test.py` 默认按同一周期更新上层。v6 动作为 12 维关节残差，加回 vx 偏移仍是实验计划。
- [11 月 11 日实验计划](towing_velocity_residual_experiment_2026-11-11.md) 记载当时已用部署侧老 PPO 从零启动 50 Hz v6 训练。[同日已公布评测](towing_upper1500_eval_2026-11-11.md) 使用的 `model_1500.pt` 训练周期为 0.05 s（20 Hz）。
- Windows 工作区未找到该轮 50 Hz 的配置、迭代日志或权重，未执行训练或回放。确认实际训练节拍与完成状态需要训练机该 run 的 `params/env.yaml`、迭代或 TensorBoard 日志及最终 checkpoint。确认评测需要对应 checkpoint 的回放报告和上层周期记录。
