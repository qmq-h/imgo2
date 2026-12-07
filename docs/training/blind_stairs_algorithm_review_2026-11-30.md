# 最高约 18 cm、本体感知登阶：PPO 与 HIMLoco 源码复审

核对日期：2026-11-30。用户本轮确认：希望一份策略适应多种阶高，最高约 18 cm，实机仅使用 IMU 和关节反馈。本轮重点是上楼；此前两阶上下楼和平地保留的目标见[18 cm 路线](ppo_18cm_stairs_route_2026-11-13.md)，未在本轮撤销。暂按一段楼梯内阶高一致、不同楼梯阶高不同评估；每一级不等高属于额外测试分布，仍待确认。

> 同日后续：用户决定先评估正常行走HIM，当前结论见[开训复审](himloco_walking_readiness_2026-11-30.md)。上游核对补充：3:48特权target不等于policy不是单独判错依据；HIM确定待修项为历史缓存与loss日志。部署mapping/PD的旧差异也应以新记录实读为准。

> 同日最新选择：用户决定本对话先尝试PPO平地/上楼混合策略，当前工作入口为[奖励改法与参考工程](ppo_stairs_reward_recipe_2026-11-30.md)；本文保留此前选型依据，不代表已经开始HIM或PPO训练。

> 2026-12-02 更新：[混合地形公开工程与本项目实测](#混合地形公开工程与本项目实测)补充最新 PPO 训练结果和可对照的历史策略方案。

## 结论与本轮状态

PPO 适合继续作为优化算法。针对上述传感器约束，最终架构优先考虑带历史编码和状态估计的 PPO，例如 HIMLoco；现有单帧 PPO 适合作为首个可复用基线。HIMLoco 仍用 PPO 更新策略，不是放弃 PPO 后换一个完全不同的优化器。该建议来自结构与任务需求分析，尚无本项目同条件实验能证明 HIM 优于现有 PPO。

**已修复：无新增训练或控制代码修复。已完成：** 当前 PPO 观测、地形、奖励、命令与加载入口静态核对；现有 HIM 诊断在 CPU 上重新运行，复现历史边界和 target 契约问题；更新传感器决定和选型依据。

**待修复／待确认：** HIM-TRAIN-01、HIM-LOG-01 仍开放；楼梯专项地形、重置、指令、奖励、成功判据与课程尚未实现；18 cm 动作/碰撞/力矩可达性、短训、同条件比较和实机通过率未验证。缺实际目标楼梯的阶数、踏面/平台尺寸、速度要求，以及是否要求每一级阶高不同。此前 30–40 cm 踏面、连续两阶可作为首个候选，不直接推广到长楼梯。

本轮未改训练配置、模型、部署或权重，未启动 Isaac、长训练或硬件。工作树原有 README 与执行器网络文档修改保留。`git pull --ff-only` 因 `.git/FETCH_HEAD` 只读失败，本记录以本地工作树为准，未提交或推送。

## 当前源码支持什么

以下路径均相对仓库根。

| 项目 | 源码事实 | 对多高度楼梯的意义 |
|---|---|---|
| PPO 入口 | `scripts/rl_lab/ppo/train.py` 位于 `imgo2_rl/`，导入外部 `rsl_rl.runners.OnPolicyRunner`；rough 任务注册指向 `Imgo2RoughEnvCfg` | 不能把仓库另一份自定义 `rl_lab/algorithms/ppo.py` 当成该入口实际运行的算法 |
| 地形 | `base_move/rough_env_cfg.py:55–60` 把正、反金字塔阶高都覆盖为 `(0.025, 0.08)` | 已有多阶高训练机制，当前配方没有 18 cm；仅扩大范围不会补齐任务定义 |
| 生成器与课程 | 公共环境引用安装环境的 `ROUGH_TERRAINS_CFG`，保留 `terrain_levels_vel` | 本机配置是 10 行/20 列、8×8 m，台阶踏面 0.3 m。难度分层生成；每块楼梯阶高由 difficulty 插值决定，不是每步在线重建或逐阶独立抽样 |
| 初始化与升降级 | `max_init_terrain_level=5`；默认课程按离出生点距离及指令速度升降 | 初期并非全部从最低阶开始；走远或平均地形等级高，不等于完整登阶成功 |
| PPO Actor | 角速度 3、重力 3、指令 3、q 12、dq 12、上一动作 12，共 45 维；显式关闭线速度和高度扫描，无多帧编码 | 是单帧本体感知策略，上一动作仍提供部分闭环信息。Critic 保留地形高度，不等于实机策略能提前看到楼梯 |
| 奖励 | `feet_height_body` 权重 −4、目标 −0.23；姿态 −5、机身 z 速度 −5、高度 −16；mirror 约束对角 thigh/shank | 需实测登阶时各项贡献。摆动足目标是机身系 z，不能解释为 23 cm 净空，也不能把它改成 0.18 来表示 18 cm 台阶 |
| 命令 | vx ±1.2、vy ±0.8、wz ±1；xy/yaw 初始分布较宽 | 专项初期应沿楼梯轴向前进，减少无效横穿和背离楼梯样本；后续再扩展接近角 |
| 慢速死区 | `mdp/commands.py:49–54` 将平移指令范数 ≤0.2 m/s 清零 | 例如 vx=0.15、vy=0 会变成零。慢速登阶需为新任务配置死区，不能仅填一个更小的速度范围 |
| 终止 | rough 与 HIM 都将 `illegal_contact=None` | 不能用 episode 长度证明没有跌倒；专项需定义合理机身碰撞/失稳失败与成功事件，避免将正常脚端触阶当失败 |

训练源码基准目录为 `imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/`。奖励具体语义和拟议文件拆分沿用[18 cm 实施清单](ppo_18cm_stairs_route_2026-11-13.md#代码修改清单同日补充尚未实施)，此处不重复展开。现有 5/8 cm 双引擎视频是固定工况筛选结果，见[记录](../research/defense_stairs_2026-11-23.md)，不是 18 cm 或多初态通过率证据。

## 算法选择

| 路线 | 与当前代码的关系 | 本轮判断 |
|---|---|---|
| 现有单帧 PPO | 现有 45 维与部署入口可复用；需新增楼梯专项环境 | 最快建立基线；不能因缺少历史就断言一定上不了 18 cm |
| PPO + 历史堆叠、编码器或 GRU | 不一定需要 HIM 的辅助损失，但要新增历史/隐状态及部署重置契约 | 是有效的中间对照，不能把收益全部归于 HIM 对比学习 |
| HIMLoco | PPO + 历史估计器，显式速度与隐变量输入 Actor；现有实现当前帧加过去 5 帧，270 维输入 | 更符合仅 IMU/关节反馈的适应目标，建议作为最终候选；必须先修本仓库实现再训 |
| PPO + 地形感知 | 需要实机地形输入及新导出/部署契约 | 不属于本次用户选择；训练期 Critic 使用特权高度仍可保留 |

HIM 的历史可帮助根据接触引起的姿态、关节和速度变化调整控制，不会直接提供未接触首阶的高度和距离。若两种前方地形尚未影响任何本体观测，任何仅依赖这段历史的策略都无法凭空区分它们。未知首阶、接近距离和后续不等高台阶需作为独立压力测试；这不是断言盲走不可能，而是评估边界。

HIM 原论文明确使用 PPO 更新策略，训练地形含 5–23 cm 阶高、20–40 cm 踏面；实机楼梯基准含 A1 的 16 cm 与 Aliengo 的 17 cm。说明这条技术路线值得尝试，不能将其他机器人结果当成本项目的 18 cm 能力或成功率。来源：[作者论文](https://junfenglong.com/HIMLoco/static/pdfs/HIMLocomotion.pdf) §3、附录 A.3/B.1；[作者源码](https://github.com/Sage-PhysicalAI/HIMLoco/blob/main/rsl_rl/rsl_rl/algorithms/him_ppo.py)。访问日期 2026-11-30。

## HIM 复现结果与修复前置

根因与完整修法仍集中在[HIM 训练说明](himloco_training_guide_2026-11-05.md#同日补充target逐段解释完整问题边界与课程)和其中接口复审链接；本轮确认问题仍存在：

1. 估计器取 `next_critic_obs[:,3:48]` 作为 45 维 target，与当前下一帧 policy 的字段不一致；即使改为 `:45`，critic 的 q/dq 排序与 dq 缩放仍需处理。必须明确要学习的 target 契约，不能单凭这个切片断言训练数学上必定失败。
2. wrapper 初始化 reset 后没有填充首帧；done 后旧回合历史仍保留；显式 reset 返回单帧 45 维且未清理 270 维缓存。CPU 诊断实际执行当前 `step/reset`，复现后两项；初始化丢首帧另经源码核对。
3. `HIMPPO.update()` 计算均值后仍返回最后 minibatch 的 estimation/swap loss；静态确认，未修复。
4. 训练与旧部署 YAML 的关节映射、默认角、PD、缩放及裁剪契约仍需完整对齐。这里未重跑旧部署策略，也不能推断旧权重由当前源码训练。

只改环境奖励或 C++ YAML 无法解决上述历史和训练 target 问题。修复后要先验证输入/输出与跨回合行为，再做小环境短训；直接在当前 HIM 任务上长训会混淆实现问题和选型效果。

## 训练方案与判断标准

建议新增独立楼梯任务，让 PPO 基线和修复后的 HIM 使用相同机器人、动作接口、地形、奖励、随机化和评估场景。具体模块清单沿用前文链接；任务名仍是建议，尚未注册，本文不提供能被误当成现成入口的启动命令。

- **几何与物理先行：** 按实际动作裁剪范围检查 18 cm 登阶的落脚、抬腿、腹部/小腿碰撞和负载力矩。机械关节极限与当前策略允许的动作范围应分别核对。上楼承重和实机执行器动态还受 ACT-NET-01 的未完成标定限制。
- **一份策略覆盖多高度：** 首轮采用等高直线楼梯，阶高按 4–8 → 10–12 → 14–15 → 18 cm 逐步开放；每级继续混合已学低阶，保留平地。范围与阶段是候选初值，最终按独立通过率调整。最终测试必须显式生成精确 18 cm，不能依赖随机最高难度恰好采到端点。
- **训练分布：** 上楼作为主要任务，先小接近角和沿轴命令，再增加出生距离、进阶角、踏面深度及阶数；平地起停/转向继续保留。每级不等高若成为需求，需另加逐阶扰动和测试，现成金字塔范围不自动满足它。
- **任务目标：** 跟速之外记录沿楼梯方向进度、停滞、成功登顶并站稳；按实际支撑/落脚面定义净空和机身高度。允许必要俯仰、垂向运动及前后腿不同时序，保留失稳横滚、滑移、碰撞和限矩约束；不凭权重静态大小断言失败原因。
- **状态信息：** Actor 只用部署可得的本体反馈、命令、上一动作及历史；Critic、奖励、reset 和课程可用仿真特权高度。不能把仿真接触传感器真值直接加入实机 Actor，除非已有等价可验证输入。
- **训练起点：** 同 45 维 PPO 可先选完整 checkpoint 开独立 warm-start run，并与从零训练对照；从同条件回放选择起点，不强制沿用 11/13 选出的旧 6999。HIM 结构/输入不同，不能普通 resume PPO 权重；需要新 run 或明确的部分权重迁移。
- **公平比较：** PPO 当前每环境 rollout=24，HIM=100；以相同迭代数比较不是同样样本预算。记录总 transition、训练耗时和多个随机种子，固定测试阶高/踏面/初态。至少报告分阶高登顶率、时间、停滞、摔倒、姿态、限矩/擦碰与平地退化；此前下楼目标另行测试，不从上楼成绩推断。

如果最终只保留一条新架构，建议选修复后的 HIM 或类似历史状态估计 PPO；若目标是先尽快建立一版能验证的登阶控制，则复用现有 PPO 做专项基线。两者共享楼梯任务投入，结果再决定是否保留 HIM 的额外复杂度。

## 验证依据与可复现性

实际执行：

```bash
# 仓库根目录；复现问题，不是修复验收
/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python imgo2_rl/scripts/tools/check_himloco_training_contract.py
/usr/bin/python3 imgo2_rl/scripts/tools/check_ppo_rough_config.py
git diff --check
```

前两项退出码均为 0。第一项用 Python 3.11.15 + torch 在 CPU/模拟环境执行现有方法，复现字段和历史问题；第二项用系统 Python 3.10.12 做语法/权重/选择器核对，不证明 Isaac 构造或任何通过率。该 PPO 检查还输出历史解析算例，本轮不将其作为摆动足净空或新登阶运行数据。

`importlib.util.find_spec` 确认本机 Isaac Lab 来源为 `/home/tommy0929/Documents/IsaacLab-rsl5/source/isaaclab/isaaclab/`，读取该目录下 `terrains/config/rough.py`、`terrains/terrain_generator.py`、`terrains/trimesh/mesh_terrains.py`，以及同安装树 `isaaclab_tasks/.../velocity/mdp/curriculums.py` 核对实际生成和距离课程。该路径仅记录本机验证环境，不是跨机器配置。官方语义参考 [Isaac Lab 2.3.2 地形 API](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.terrains.html)。

已核对源码 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `base_move/rough_env_cfg.py`（上述训练配置目录） | `c49592c9531223ddf15da0a0721a7d167eabab8ace0cf03388f78e065fb5a242` |
| `imgo2_rl/scripts/rl_lab/rl_lab/modules/him_estimator.py` | `da1f44a80c7194dfa14e3119e78d521cfc778171308340f99cb0e79e3c3a43ac` |
| `imgo2_rl/scripts/rl_lab/rl_lab/wrapper/himloco_vec_env_wrapper.py` | `5bd68951c3f06fc68c7b5d56207568e53ae523226404b43462c15e77d618e495` |

上述结果仅界定当前源码状态；18 cm 通过率、HIM 相对收益和实机能力都仍待运行验收。

## 混合地形公开工程与本项目实测

2026-12-02 核对。固定评估里，早期混合 PPO 的 11999 轮模型在平地 0/360 跌倒或机身触地，完整上下楼通过 285/360，18 cm 全程仅 1/36。最近的 12499 轮模型改善平台下楼，18 cm 独立上楼则从起点 17/18 降至 0/18，平地机身晃动和落脚时差也变大。训练中改变了多项奖励与采样，现有结果无法区分单项责任。 [项目固定对照](ppo_stair_course_2026-12-01.md#高阶训练固定评估)

| 参考工程 | 可核对的训练要素与验证范围 |
|---|---|
| Go2 RL Lab / RoboGauge | 作者仓库的 `go2-mixed` 是标准 PPO 混合地形任务，另有同环境的 MoE-CTS。论文 §III.C 和附录 B/C 给出按地形与速度配置跟速目标、平地高速时的对称约束及多地形奖励表。论文中仅本体感知的 MoE-CTS 在实机 Go2 走完 85 级 15.5 cm 阶梯，并有 10 cm 上升与 15 cm 下降的木梯测试。公开实机成绩属于该策略，标准 PPO 入口用于环境和算法对照。当前 Lab 分支要求 Isaac Lab 3.0／Isaac Sim 6.2。 [训练代码](https://github.com/wty-yy/go2_rl_lab) · [奖励、课程和实机对照](https://arxiv.org/html/2602.00678v2) · [评估代码](https://github.com/wty-yy/RoboGauge) |
| HIMLoco | 使用 IMU 和关节历史估计速度及潜在状态，再通过 PPO 更新策略。作者报告 A1 的 16 cm 短楼梯，以及 Aliengo 的 17 cm 长楼梯上行。仿真训练阶高是 5–23 cm。附录 A.1、A.3 和 B.1 分别列奖励、地形和实机条件。原代码使用 Isaac Gym，仓库声明 CC BY-NC-SA 4.0。 [作者源码](https://github.com/Sage-PhysicalAI/HIMLoco) · [作者论文](https://junfenglong.com/HIMLoco/static/pdfs/HIMLocomotion.pdf) |
| Isaac Lab v2.3.2 的 Rough 配置 | 官方实现有正反金字塔楼梯，两者默认阶高范围各为 5–23 cm，可直接核对生成器接口。这个范围是地形参数。Imgo2 的 rough 配置还会覆盖阶高。 [官方地形源码](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/terrains/config/rough.py) · [官方 Go2 任务](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py) |

**下一次对照的建议**。保留标准 PPO 优化器，优先用同一地形、奖励、速度指令和采样步数比较单帧 Actor 与短历史 Actor。平地用机身竖向速度、姿态角速度、对角落脚时差和跌倒率选 checkpoint。楼梯按高度分开报告独立上楼、平台下楼和完整路线。接触历史能帮助估计刚发生的支撑变化，首阶尚未产生不同本体信号时，两个地形对策略仍然不可区分。

**本次完成**。核对公开代码、作者论文及本项目固定数据。属于选型复审，无训练代码修复。**待确认**。同条件历史 PPO 是否能改善本机 18 cm 和平地表现，HIM 历史缓存修复与部署契约见既有问题项。未启动训练或实机，`git pull --ff-only` 因本机 Git 元数据只读失败。
