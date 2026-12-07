# 楼梯 PPO 采样、奖励与 Critic 复核

## 训练预算

| 训练 | 并行环境 | 每环境每轮控制步 | PPO 更新轮数 | 合计环境控制步 |
|---|---:|---:|---:|---:|
| Imgo2 金字塔楼梯 10 帧，正式日志 | 4,096 | 24 | 1,500，已运行 | 147,456,000 |
| Go2 RL Lab `go2-mixed`，公开默认配置 | 16,384 | 24 | 100,000，配置上限 | 39,321,600,000 |

Go2 每轮采样量是本次的 4 倍，若跑满配置，整次是约 267 倍。这两组数字是全地形控制步，未扣除平地、站立和其他地形，也未独立统计上楼台阶前的有效尝试。现有数据未给出 Go2 普通 PPO 达到目标的实跑轮数。[本次训练与固定评估](ppo_pyramid_history10_eval_2026-12-03.md) · [Go2 训练说明](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/README.md) · [Go2 PPO Runner](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/rsl_rl_cfg.py#L13)

## 上楼奖励和有效样本

10 帧策略的后两段平均回报从 62.46 增至 63.02，末段独立上楼课程成功率仍为 0。固定评估的独立上楼为 0/180，下楼为 96/180。之前训练好的单帧 `model_11000.pt` 在同套固定评估中独立上楼为 139/180。两者训练起点与预算有差异，失败的具体台阶和原因还需回放核实。[评估与曲线](ppo_pyramid_history10_eval_2026-12-03.md)

现有上楼进度奖励正向部分按首次到达的水平距离计分，抬脚奖励检查上楼段临近立板的摆动足净空，登顶奖励在平台稳定后触发。下楼另有首次在更低踏面承重的奖励。建议先记录到达首阶、各阶首次承重和登顶，按阶高与路线分别统计，配合观察脚尖碰撞、摆动足净空和实际承重。若能频繁到达台阶但落脚难以承重，可以仿照下楼项，为上楼时每只脚首次在更高踏面稳定承重给奖励，同一只脚重复踩同一级只记一次。若接触首阶的样本本来就少，先从课程和出生位置增加低阶上楼尝试。保留独立的平地速度跟踪、对角触地时差和机身角速度指标。[奖励配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py#L79) · [奖励实现](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py)

## Critic 和训练对照

当前 Critic 的 235 维已含单帧本体观测、真实机身线速度及 187 个高度点。10 帧配置将 Actor 改为 450 维，Critic 维数维持 235。Go2 Mixed 的 Critic 还用四足接触力等额外训练信息。建议保留现有 Critic 跑基线。若单独做 Critic 对照，优先增加四足接触负载，并固定 Actor、奖励、地形、种子和采样预算，以分段的价值预测误差和固定场景通过率比较。Critic 输入改维后，旧 Critic 首层需重新初始化或做显式权重迁移。实机 Actor 的传感器输入由其独立观测组决定。[本项目观测实测](ppo_stair_course_2026-12-01.md#10-帧观测-ppo-对照) · [Go2 观测配置](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/env_cfg.py#L344)

本轮核对了 Runner、奖励触发和已保存的评估数据。验证改动收益需要可用的 Isaac Lab 训练机与对应 checkpoint，并补录分阶承重轨迹。建议以旧 45 维 `model_11000.pt` 为起点，保留同预算的原配方对照。先看 200–500 轮的分段指标，再根据趋势决定是否增加预算。每次只改课程、奖励或 Critic 中的一个因素。本轮无训练代码修复、无新增训练结果。
