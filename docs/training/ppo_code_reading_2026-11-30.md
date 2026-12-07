# PPO 框架、执行链路与原理对照

核对日期：2026-11-30。依据本地 `a03f02b` 加当前工作区源码；已有未提交改动保留。本文以 `Imgo2-basemove-flat-ppo` 为最小阅读样例，再说明 rough 的差异。仅做源码、依赖定位和文档核对，未启动仿真、训练、导出或硬件。

## 1. 先确认读的是哪套 PPO

当前推荐入口 [ppo/train.py](../../imgo2_rl/scripts/rl_lab/ppo/train.py) 第 95 行明确使用 `from rsl_rl.runners import ... OnPolicyRunner`，第 107 行使用 Isaac Lab 的 `RslRlVecEnvWrapper`。**目录叫 `rl_lab/ppo`，实际普通 PPO 核心仍来自外部 `rsl_rl` 包。** `scripts/rsl_rl/train.py` 也使用外部 RSL-RL；本轮沿推荐入口阅读，不将两个入口视为始终完全相同。

仓库内 `scripts/rl_lab/rl_lab/{runners/ppo_on_policy_runner.py,algorithms/ppo.py,modules/actor_critic.py,storage/rollout_storage.py}` 是另一套自有实现。它适合辅助理解旧式合并 ActorCritic 结构，但不属于上述普通 PPO 入口的执行链。AMP/HIM 等分支另有自己的入口和扩展，不先混入本阅读路线。

本机用 `/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python` 的 `importlib.metadata.version()` 和 `importlib.util.find_spec()` 实际确认：

| 组件 | 本机解析位置 |
|---|---|
| RSL-RL | `rsl-rl-lib==5.0.1`；`/home/tommy0929/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/rsl_rl/` |
| Isaac Lab | `/home/tommy0929/Documents/IsaacLab-rsl5/source/isaaclab/isaaclab/` |
| Isaac Lab RL 适配 | `/home/tommy0929/Documents/IsaacLab-rsl5/source/isaaclab_rl/isaaclab_rl/` |

这些绝对路径是本机阅读定位，不能直接当作其他机器的安装配置。入口只规定 RSL-RL 最低版本 3.0.1，因此服务器可能使用不同布局。核对其他解释器时可运行以下只读定位命令，不启动模拟器：

```python
import importlib.metadata as metadata
import importlib.util as util
print(metadata.version("rsl-rl-lib"))
for name in ("rsl_rl", "isaaclab", "isaaclab_rl"):
    print(name, util.find_spec(name).origin)
```

## 2. 从入口到训练的框架

```text
scripts/run_isaaclab.sh                    选择解释器、补库路径与共享脚本路径
  → scripts/rl_lab/ppo/train.py            启动 AppLauncher，解析 CLI / Hydra
  → import imgo2_rl.tasks                 发现任务并执行 Gym 注册
  → base_move/__init__.py                 task ID → 环境配置 + 算法配置
       ├─ flat_env_cfg.py                 平地配置，继承 rough
       ├─ rough_env_cfg.py                Imgo2 模型、观测/动作/奖励覆盖
       ├─ ../velocity_env_cfg.py          公共场景、MDP 管理器与时间步
       └─ agents/rsl_rl_ppo_cfg.py         网络、PPO 超参数、采样与保存频率
  → handle_deprecated_rsl_rl_cfg          将旧 policy 配置适配实际 RSL-RL 版本
  → gym.make → ManagerBasedRLEnv          创建机器人与仿真、各类 manager
  → RslRlVecEnvWrapper                    统一 TensorDict / reward / done 接口
  → rsl_rl.runners.OnPolicyRunner
       → PPO.construct_algorithm         创建 actor、critic、rollout storage
       → learn                           采样 → GAE → 更新 → 记录/保存
```

源码入口：

| 先找什么 | 文件与关键位置 | 阅读时要回答的问题 |
|---|---|---|
| 任务注册 | [base_move/__init__.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/__init__.py)，两个 `*-ppo` 的 `gym.register` | task ID 最终指向哪两个配置类？ |
| 训练组装 | [ppo/train.py](../../imgo2_rl/scripts/rl_lab/ppo/train.py)，95、124、183、216、220、264 行 | 算法从哪里 import？环境、wrapper、runner 谁先创建？ |
| 公共环境 | [velocity_env_cfg.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)，`ActionsCfg`、`ObservationsCfg`、`RewardsCfg`、`LocomotionVelocityRoughEnvCfg` | 观测、动作、奖励、终止、随机化、课程分别由谁管理？ |
| 最终覆盖 | [rough_env_cfg.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/rough_env_cfg.py)，31 行起；[flat_env_cfg.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/flat_env_cfg.py)，8 行起 | 父类定义里哪些项被改值或置为 None？ |
| 算法参数 | [rsl_rl_ppo_cfg.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/agents/rsl_rl_ppo_cfg.py)，10 行起 | 一轮采多少数据、用几遍、网络多大？ |

环境继承是 `LocomotionVelocityRoughEnvCfg → Imgo2RoughEnvCfg → Imgo2FlatEnvCfg`；读完父类必须继续读子类的 `__post_init__()`。例如公共 policy 定义了线速度和地形扫描，rough 子类把它们置为 `None`，不能据公共定义认定 actor 使用它们。

## 3. 一拍控制如何走完

当前 actor 的 45 维输入按配置顺序为：

| 切片（从 0 开始） | 量 | 预处理 |
|---|---|---|
| `[0:3]` | 机身角速度 | scale 0.25 |
| `[3:6]` | 机身坐标系投影重力 | scale 1 |
| `[6:9]` | 速度指令 vx、vy、yaw rate | 当前该项 scale 1 |
| `[9:21]` | 相对默认姿态的 12 维关节角 | scale 1 |
| `[21:33]` | 相对默认关节速度的 12 维反馈 | scale 0.05 |
| `[33:45]` | 上一动作 | scale 1 |

policy 还启用配置的观测噪声与各项 clip；不要把未缩放的物理量直接当成网络输入。关节顺序由 rough 显式指定为 FL、FR、RL、RR，每腿 hip、thigh、shank。

这是非对称 actor-critic：flat 的 critic 保留机身线速度，配置推导为 48 维；rough critic 还保留高度扫描，维数由传感器配置决定。critic 不等于 actor 的输入，部署策略也无需部署 critic。上述维数为源码推导，本轮未重新构造 Isaac 环境确认打印值。

本机 5.0.1 的网络类是 `rsl_rl.models.MLPModel`，actor 与 critic 为独立对象：

```text
actor： 45 → 512 → 256 → 128 → 12 维高斯均值
                                      + 可学习、与状态无关的标准差
critic：48 → 512 → 256 → 128 → 1 个状态价值（flat）
```

隐藏层激活为 ELU。训练 `PPO.act()` 调用 `actor(obs, stochastic_output=True)` 采样动作，并保存采样时的 `V`、`log_prob`、分布参数；推理默认使用确定性均值。当前配置关闭经验观测归一化，但手动 scale 和噪声仍存在；它也不等于关闭优势归一化。

动作到物理的完整顺序是：

```text
高斯采样的 12 维原始动作 a
  → wrapper 把 a 限幅到 [-3, 3]
  → JointPositionAction：q_default + scale × a_clipped
  → action term 对处理后的目标角再按 [-3, 3] rad 限幅
  → PD/DCMotor 执行器产生受限制的力矩
  → PhysX 推进 4 个物理步
  → 终止判定、奖励、必要的 reset、命令更新与新观测
```

这里髋关节 scale 为 0.125，其余为 0.25；默认角每腿为 `[0, 0.87, -1.82]` rad。[assets/imgo2.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/assets/imgo2.py) 的普通 `IMGO2_CFG` 使用 `DCMotorCfg`，stiffness=25、damping=0.5。可用 `τ≈Kp(q_target−q)−Kd·dq` 理解主干，但实际还有电机与力矩限制。策略输出的是位置偏移，不能直接解释成力矩或足端轨迹。

时间尺度：`sim.dt=0.005 s`、`decimation=4`，所以策略每 0.02 s 决策一次，即 50 Hz；一次动作跨 4 个物理步。episode 上限默认 20 s，和 rollout 长度不是一个概念。

奖励先由配置的 `RewTerm.func` 计算，再由 Isaac Lab `RewardManager.compute()` 汇总：`r_t = Σ(weight_i × term_i × step_dt)`。自定义函数见 [mdp/rewards.py](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/mdp/rewards.py)。例如 `track_lin_vel_xy_exp` 用速度误差指数核并乘姿态门控。算法只接收最终 reward 张量，不直接理解“抬脚”或“跟速”。

## 4. 一轮训练如何对应 PPO 原理

在本机 RSL-RL 5.0.1 中按以下顺序读；路径均相对第 1 节的外部 `rsl_rl/` 根目录，行号为本轮核对值：

| 环节 | 源码位置 | 原理与数据 |
|---|---|---|
| 外层循环 | `runners/on_policy_runner.py:56`，`learn()` | 固定当前采样策略，采一批数据，再更新它 |
| 创建对象 | `algorithms/ppo.py:473`，`construct_algorithm()` | 根据 obs groups 构造 actor、critic、storage |
| 采样 | `algorithms/ppo.py:139`，`act()` | `a~π_old(a|o)`，保存旧 log probability 与价值 |
| 存一步 | `algorithms/ppo.py:152`，`process_env_step()`；`storage/rollout_storage.py:170` | 补上 reward/done，做 timeout 处理，写 transition |
| 算优势 | `algorithms/ppo.py:187`，`compute_returns()` | 对 rollout 从后向前递推 GAE 与价值目标 |
| 分批复用 | `storage/rollout_storage.py:222`，`mini_batch_generator()` | `[T,N,...]` 展平成 `[T×N,...]`，分 minibatch 训练多 epoch |
| 新旧概率比 | `algorithms/ppo.py:296` 起 | 用当前策略重新计算同一旧动作的 log probability |
| value/entropy | `algorithms/ppo.py:304` 起 | 训练 critic，保留探索 |
| 梯度更新 | `algorithms/ppo.py:361` 起 | backward、梯度裁剪、optimizer.step |
| 清空采样 | `algorithms/ppo.py:402` 起 | 本轮数据更新后清空，下一轮重新采样 |
| 网络与分布 | `models/mlp_model.py:82`；`modules/distribution.py:131` | MLP 前向、高斯采样、log probability、entropy |

核心递推（先将真正终止和 timeout 的实现区别放到下一段理解）：

```text
δ_t = r_t + γ(1−done_t)V_old(c_{t+1}) − V_old(c_t)
A_t = δ_t + γλ(1−done_t)A_{t+1}
R_target,t = A_t + V_old(c_t)
```

`c_t` 表示 critic 观测。先用未归一化的 A 形成价值目标，随后 actor 使用标准化优势。rollout 的最后一步若未 done，还要用最后观测的 critic 价值 bootstrap。时间截断经 wrapper 放到 `extras['time_outs']`；本机 `process_env_step()` 先按源码中的已存 transition value 给 reward 加 bootstrap 项，之后递推仍按 done 切断。不要把“物理失败终止”“时间截断”“仅采满24步”都理解为未来价值必为零，也不要误写成此处显式读取了 terminal observation 的价值。

PPO 的概率比与最小化损失是：

```text
ρ_t = exp(log π_θ(a_t|o_t) − old_log_prob_t)
L_policy = −mean[min(ρ_t A_t, clip(ρ_t,1−ε,1+ε) A_t)]
L_total = L_policy + c_v L_value − c_e mean[entropy]
```

源码先取负号再 `torch.max`，等价于公式中的“负的 min”。`a_t` 是采样时保存的同一动作；`old_log_prob` 在多 epoch 更新期间保持不变。**不需要在每个 minibatch 再复制一份旧网络**，旧概率已经存进 storage。

本项目当前还启用 clipped value loss；`schedule='adaptive'` 时根据新旧高斯策略的 KL 调整学习率，并非给上述 loss 再加一个 KL 惩罚项。`clip_param=0.2` 表示 PPO 概率比目标的裁剪阈值，不能解释成“每个权重最多改20%”或“动作最多变化20%”，也不是严格保证每个样本更新后概率比都落在该区间。

| 当前配置 | 含义 |
|---|---|
| `num_steps_per_env=24` | 每个环境采24个控制步，即0.48 s仿真片段 |
| `scene.num_envs=4096` | 默认并行环境数，可被CLI覆盖 |
| `4096×24=98304` | 默认一轮 transition 总数 |
| `num_mini_batches=4` | 默认每批24576条 |
| `num_learning_epochs=5` | 同一批rollout复用5遍，一轮20次optimizer.step |
| `gamma=0.99, lam=0.95` | 折扣和GAE参数 |
| `clip_param=0.2` | PPO概率比/value裁剪参数 |
| `entropy_coef=0.01` | 总损失中熵项系数，符号为负 |
| `learning_rate=1e-3, desired_kl=0.01` | 初始学习率与自适应KL参考值 |
| `max_grad_norm=1` | 梯度范数裁剪 |

iteration 是一轮“采样+更新”；epoch 是对这批数据的一遍更新；episode 是单个机器人从 reset 到终止的一回合。一个 rollout 可跨越多个 episode，也可仅覆盖一个 episode 的片段。PPO 多次复用本轮数据仍属于 on-policy，不等同于长期 replay buffer。

理论来源：[PPO 原论文](https://arxiv.org/abs/1707.06347)讨论交替采样与多 epoch minibatch 更新；[GAE 原论文](https://arxiv.org/abs/1506.02438)解释优势估计的偏差/方差折中。这里的具体接口、数值、网络和 timeout 处理以核对的本机源码为准。

## 5. 回放、导出与部署

[ppo/play.py](../../imgo2_rl/scripts/rl_lab/ppo/play.py) 的主干是：创建匹配环境和 runner → load checkpoint → `get_inference_policy()` → 正式导出 → 回放。193 行起获取推理策略，199 行起根据版本选择导出方法。本机5.0.1调用 runner 的 `export_policy_to_jit/onnx`；旧版分支使用 Isaac Lab 导出函数，不能把旧版分支说成当前始终执行的路径。

```text
训练 model_*.pt（网络+优化器等训练状态）
  → 对应 PPO play.py 正式导出
  → checkpoint 同级 exported/policy.pt 与 policy.onnx
  → 部署读取 policy.pt
  → 45维观测 → actor确定性动作 → 缩放/默认角/PD → 电机或仿真
```

部署不计算 GAE、不训练 critic、不计算 PPO loss。独立真机侧可读 [real/sdk/policy_runner.cpp](../../imgo2_deploy/real/sdk/policy_runner.cpp)，`forward()` 检查45维输入/12维输出，`infer()` 组装观测、限幅并生成目标。仿真和真机完整主入口见 [项目架构指南](../maintenance/project_architecture_2026-10-12.md)。

## 6. 建议按这个顺序阅读

1. 先看任务注册和两份配置，明确“问题定义”与“优化算法”各由谁负责。
2. 用 flat 阅读45维观测、12维动作和一拍控制；逐层检查 `__post_init__()`。
3. 跳到实际外部 runner 的 `learn()`，暂时跳过日志、分布式、RND和symmetry扩展。
4. 依次读 `act → process_env_step → compute_returns → update`，在纸上记下一个 transition 含哪些量。
5. 对照 GAE 递推、概率比、clipped surrogate、value loss和entropy四部分公式。
6. 最后看 `MLPModel`、高斯分布、storage 的批量维度，再读 play 与部署。

仓库自有实现可作为第二遍对照：`ppo_on_policy_runner.py:83` 是外层循环；`algorithms/ppo.py:90/116/120` 对应动作、returns和更新；**它的 GAE 递推在 `storage/rollout_storage.py:124`**。这与本机5.0.1把GAE放在算法类中不同。旧式 `ActorCritic` 的 `act/act_inference/evaluate` 对应本机独立 actor/critic 模型承担的职责。

## 7. 已修复、待确认和验证边界

- 已修复（文档）：补齐普通PPO实际外部依赖、版本适配、环境/算法分层、原理与函数对照，以及原始动作限幅和处理后目标角限幅的区别。无生产代码修复。
- 已验证：使用上述真实Conda解释器读取依赖版本与模块解析位置；逐项静态核对入口import、注册、配置继承、网络/分布、GAE、损失、storage、环境step与正式导出分支；文档相对链接和指定外部源码位置做存在性核对。
- 待确认：服务器实际解释器/RSL-RL版本、特定训练run保存的env.yaml/agent.yaml及环境打印维数。需这些运行产物才能把“当前默认源码”与“某个已有checkpoint的原始训练设置”对应起来；本轮未对特定checkpoint作结论。README问题表沿用 `RESEARCH-LEARN-01` 跟进，训练和实机验收沿用原条目。
- 同步限制：`git pull --ff-only` 因 `.git/FETCH_HEAD` 只读失败；未声称已同步远端。本文不是运行验收报告，不改变现有训练/部署问题状态。

核对源码的 SHA-256 前12位如下；其他机器对照时先确认内容版本，不能仅依靠文件日期。

| 文件 | SHA-256 前12位 |
|---|---|
| 推荐入口 `scripts/rl_lab/ppo/train.py` | `7343e6cc80a0` |
| `base_move/agents/rsl_rl_ppo_cfg.py` | `32a835208b8d` |
| 外部 `rsl_rl/runners/on_policy_runner.py` | `39358a0a6021` |
| 外部 `rsl_rl/algorithms/ppo.py` | `a2d35e7ad7b8` |
| 外部 `rsl_rl/storage/rollout_storage.py` | `ececf28e7412` |
