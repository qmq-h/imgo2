# Go2 RL Lab 源码复审与 Imgo2 复刻路线

2026-12-02 核对公开仓库 `lab3.0` 分支，提交 `6c95d9feef4814c25eb6536e61bb38e1d1d718d4`。逐个验证了 21 个下载源码文件的 Git blob SHA。本文把论文的 Isaac Gym 实验与当前 Lab 分支的有效配置分开。 [源码快照](https://github.com/wty-yy/go2_rl_lab/tree/6c95d9feef4814c25eb6536e61bb38e1d1d718d4) · [论文](https://arxiv.org/html/2602.00678v2)

## 与 HIMLoco 的比较

作者论文的 Go2 实机 15.5 cm 瓷砖楼梯，MoE-CTS 走完 85 级，HIM 对照走了 24 级，原生 CTS 走了 18 级。数字是同项测试里的台阶数。RoboGauge 复合分分别约 0.67、0.54、0.58。论文复现的几个基线用 8192 个 Isaac Gym 环境训练，各自从三个种子挑最高分。HIM 和 DreamWaQ 的指令限幅为 1 m/s，CTS 与论文方法为 2 m/s。结果适用于这批 Go2 实验。论文另有 10 cm 上升和 15 cm 下降的木梯实验。Imgo2 的 18 cm、12 级上楼接平台再下楼仍需独立验收。 [论文 §V–VI](https://arxiv.org/html/2602.00678v2)

## 两个训练入口

| 入口 | 共用的环境 | 网络与训练 |
|---|---|---|
| `go2-mixed` | `RobotEnvCfg`，同一套地形、奖励和指令 | 普通不对称 PPO。Actor 读 10 帧本体观测，Critic 读特权观察，网络各为 512–256–128 |
| `go2-mixed-moe-cts` | 同一个 `RobotEnvCfg` | 并行教师学生 PPO，加学生隐变量蒸馏、专家负载均衡及启用的对称数据增强 |

每帧 45 维，由机身角速度、投影重力、速度指令、相对关节位置、关节速度、上一动作组成。10 帧展平为 450 维。训练期特权观测还包括基座线速度、关节加速度及力矩、四足接触力幅值和 1.6 m × 1.0 m、0.1 m 间隔的高度扫描。共享 Actor 输出 12 个关节位置偏移。公开配置中两者都是 24 步 rollout、5 个训练 epoch、4 个 minibatch，`gamma=0.99`、`lam=0.95`、`clip_param=0.2`。混合环境默认 16384 并行环境、0.005 s 物理步、4 个物理步更新一次动作、25 s 回合。 [环境和观测配置](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/env_cfg.py#L344) · [两套 Runner 配置](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/rsl_rl_cfg.py)

## MoE-CTS 的数据流和梯度

- **CTS（Concurrent Teacher–Student）**。75% 环境使用教师、25% 使用学生，按环境索引均匀插入学生。教师把特权观测编码成 32 维向量，学生从 450 维历史预测等维向量。两组的 32 维向量都与当前 45 维拼接，进入同一个 77 输入 Actor。共用 Critic 接收特权观测和该组的隐变量。
- **MoE（Mixture of Experts）**。学生编码器有八个输出头。源码先用共享 MLP 生成特征，再用分组的 1×1 卷积实现各专家的输出头。门控从同样的历史计算八个 softmax 权重，将八个 32 维输出加权，再做 L2 归一化。源码没有为平地、上楼、下楼设固定专家编号。
- **PPO 更新**。两个组都实际与环境交互、采集动作和回报。各组 PPO surrogate 分别求均值再相加。共享 Actor、Critic、教师编码器与动作噪声由 PPO 优化器更新。学生隐变量在 Actor 的 PPO 路径上用 `no_grad`，送入 Critic 的隐变量也 `detach`。教师编码器从 Actor 的策略梯度拿信号。
- **学生更新**。PPO minibatch 更新后，用学生组同一时刻的特权观测，在 `no_grad` 下生成教师目标。学生的独立 Adam 优化器最小化 32 维 latent 的 MSE，再加 `0.01 × mean((批均专家用量 - 1/8)^2)`。这项损失约束整个批次的平均用量。学生编码器的学习率为 0.001，PPO 初始学习率也是 0.001，PPO 按 KL 自适应。
- **部署**。学生历史编码器和共享 Actor 即可推理。上游 TorchScript 每次收 45 维并内部更新按观测项组织的历史，提供 `reset()`；ONNX 使用显式历史输入。部署需复核历史的拼接顺序、初始填充、切换控制模式时的 reset、动作顺序和缩放。

[原 CTS 论文和结构图](https://clearlab-sustech.github.io/concurrentTS/) · [MoE 与门控](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/rsl_rl/rsl_rl/moe_cts/modules/moe.py#L110) · [更新流程](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/rsl_rl/rsl_rl/moe_cts/algorithm.py#L194) · [导出器](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/rsl_rl/rsl_rl/moe_cts/exporter.py)

### Imgo2 当前楼梯任务有没有教师和学生

`Imgo2-stair-course-ppo` 沿用 Rough 的 `RslRlPpoAlgorithmCfg`，走 `OnPolicyRunner`。同一个 45 维本体感知 Actor 给所有环境输出 12 维动作。235 维特权 Critic 输出价值估计，参与 PPO 的优势计算。它没有供另一策略拟合的动作或隐变量输出。加载原 `model_11000.pt` 只是初始化本次策略。通用入口虽有 `DistillationRunner` 分支，本轮核对的楼梯任务注册和 Runner 配置没有选择该分支。 [楼梯任务注册](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/__init__.py#L6) · [继承的 PPO 配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/agents/rsl_rl_ppo_cfg.py#L10) · [训练入口](../../imgo2_rl/scripts/rl_lab/ppo/train.py#L219)

现有 HIMLoco 用仿真速度和后继状态监督历史估计器。现有 AMP 用示范动作和策略动作训练判别器来产生风格奖励。它们各有额外学习信号。Go2 RL Lab 的 CTS 则有特权教师编码器和本体学生编码器，两组都采样，且在学生真实到达的仿真状态上生成教师 latent 监督。核对依据为任务注册、算法配置和模型更新源码，未修改训练代码。Imgo2 的 CTS Runner 与相关对照仍待实现和验证。

## 当前 Lab 分支实际使用的奖励

| 项 | 权重与计算 |
|---|---|
| XY、偏航跟速 | +2、+1。机身系指数误差，两个 `std=0.5` |
| 机身竖向速度、横滚／俯仰角速度 | −2、−0.05。竖向速度惩罚在第 0–1500 轮线性减至 0 |
| 机身相对地高 | 初始 −1，第 0–5000 轮线性到 −10。用 base 下方约 0.4 m × 0.3 m 区域的射线均值估地面，目标离地高 0.38 m |
| 动作变化和动作平滑 | 各 −0.01，对一阶差分和二阶差分分别求平方，惩罚上限分别 20、50 |
| 足端约束 | −0.05。足端水平速度平方乘随离地高指数衰减的系数，脚离地面越近，相同水平速度的代价越大。四足共用 base 下方估计出的地面参考高 |
| 身体接触、关节限位 | 非期望大腿／小腿接触 −1，关节限位 −2。base 接触和过大姿态另进终止 |
| 关节姿态 | 髋偏离 −0.05，大腿／小腿偏离 −0.01，平地相应站立条件下相关项放大 10 倍 |
| 执行器正则 | 默认 Newton 的关节加速度 −3e−7、绝对机械功率 −1.5e−5、力矩平方 −6e−5。源码给了 PhysX 各自的参数预设 |

当前混合任务靠跟速与通用约束训练，未配置一次性登顶、下到底奖金。源码的 `std=0.5` 是固定参数。论文附录 B 的按地形、速度和等级调跟速精度，以及论文附录 C 的多地形跟速权重 +1／+0.5，属于论文实验设置。复刻时不要把论文跟速公式、版本间权重和 Isaac Lab 的步长缩放拼成同一个配置。Imgo2 本次高阶任务的角速度惩罚、机身高度参考和阶段奖励都与这里不同。直接比较系数无法归因。 [当前奖励配置](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/env_cfg.py#L471) · [足端和基座高度计算](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/mdp/rewards.py) · [Imgo2 配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py)

## 地形、速度与奖励三类课程

- **地形**。10 行难度 × 20 列，9 m × 9 m 单块，内边 0.5 m，初始等级上限 5。平地 15%，上楼 25%，下楼 10%，其余是波浪、上／下坡、碎坡、障碍、轮胎、小方块。正反楼梯的配置阶高范围为 5–25.7 cm，踏面约 31 cm，平台 3 m。默认 mesh 版把离散阶梯转成保留棱边的闭合碰撞几何。阶高上限是生成参数。每回合记录离环境原点的最远水平距离，超过有效地块长度的半数，即 4 m，升一级。低于指令估算距离的一半且未升级时降一级。课程改变下次出生地块。
- **速度**。起步的全局指令为纵／横向 ±0.5 m/s、偏航 ±1 rad/s，第 5000、15000、25000、35000、45000 轮依次拓宽。最终上／下楼各自限制纵横向 ±1 m/s、偏航 ±1.5 rad/s。平地纵向最终为 −4.5 至 4.2 m/s。约每 5 s 重采样，边界指令采样概率 20%，零指令目标概率由 0 调至 10%。动态重采样根据距计划行程的差额和回合剩余时间来偏向足够大的移动指令，避免慢速阶段总是达不到地形升级的距离。
- **奖励**。训练进度同时逐步减弱竖向速度项、加强相对机身高度项，源码用 `common_step_counter // 24` 换算轮号。

项目现有直线全程保留登顶与到底判据。Go2 的半地块距离课程适合它的 9 m 地块和训练速度。对 Imgo2 现有 16 m 地块与 0.25–0.40 m/s 指令，应按独立上、下楼和连续路线的实际完成条件取训练样本。 [地形配置](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/terrain.py#L595) · [升降级代码](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/tasks/mixed/mdp/curriculums.py#L39) · [速度课程](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/source/go2_rl_lab/go2_rl_lab/cmd_utils/rl_gym_cmd.py#L605)

## 可实施的复刻顺序

1. **复现作者的 Go2。** 在隔离的 Isaac Lab 3.0／Isaac Sim 6.2 环境检出上述提交，先用公开的 Lab checkpoint 运行作者的 MuJoCo 上下楼和平地评估，再用同 commit 的 `go2-mixed` 与 `go2-mixed-moe-cts` 做小环境训练入口检查。精确复现实机论文用其 Isaac Gym 分支和对应发布权重。 [官方运行说明](https://github.com/wty-yy/go2_rl_lab/tree/6c95d9feef4814c25eb6536e61bb38e1d1d718d4) · [发布模型](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main)
2. **在 Imgo2 做可归因对照。** 保留本机模型、PD、关节顺序及动作缩放。在同一平地／上楼／下楼／连续路线和指令下先比单帧 PPO 与历史 PPO。上游两种算法都用 10 帧，因此后续 CTS 对照也用同样的历史。分开记录训练阶段各地形的有效采样量，周期性固定评估中间 checkpoint。保持按同一初始条件和同一总采样步数比较。
3. **先接 CTS，再加 MoE。** 在独立 Runner 中增加特权教师、学生历史编码器和共享 Actor/Critic。先验证单编码器或一个专家版的两批样本路由、GAE、超时和梯度边界，再在同样环境和预算下比较八专家、负载均衡和对称增广。上游 vendored RSL-RL 3.3.0 的接口与本机和服务器当前版本需要单独适配。增广应按 Imgo2 实际关节轴和动作符号验证。
4. **验收和导出。** 检查 reset 首帧与跨回合历史、确定性推理和 TorchScript 部署逐步同输出。保持 IMU＋关节反馈、0.02 s 周期和训练端验证过的 45 维单帧契约。验收同时比较平地晃动／对角落脚、分高度独立上楼／平台下楼／完整路线。基准独立 18 cm 上楼保留原 11000 的 17/18，平地与全程按固定测试记录比较。 [本项目固定评估](ppo_stair_course_2026-12-01.md#高阶训练固定评估)

**本次完成**。已复审源码归属、损失、奖励、地形和课程，并与论文实验区分。属于选型及复刻设计，没有训练代码修复。**待确认**。上游运行、Imgo2 接口与梯度适配、历史及部署重置、跨仿真和目标楼梯的独立验收。未运行上游训练或实机。本机 `git pull --ff-only` 因 Git 元数据只读失败。
