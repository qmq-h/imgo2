# 金字塔楼梯路线与奖励复核

## 当前终点定义

旧直梯把完整任务定义为从外侧走到高平台，再走回低地。当前凸形完整路线沿 `+X` 中线仍执行同样的顺序。新的凹形是独立下楼课程，从高外沿走向中央低平台。`pyramid_metadata()` 给每列生成对应的 `PLATFORM_END`、`BOTTOM_START` 和路线边界，`_update_success()` 根据列的角色判断可触发的事件。 [地形元数据](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/geometry.py#L97) · [出生位置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/events.py#L26) · [成功判定](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/state.py#L113)

| 路线 | 先后顺序 | 一次性奖励 |
|---|---|---|
| 凸形独立上楼 | 从外侧平地到中央高平台，成功后结束 | 登顶 +5，15 cm 和 18 cm 档再 +2 |
| 凸形完整路线 | 到中央高平台，再下对侧楼梯到外侧平地 | 登顶 +5，高阶再 +2，到底 +5 |
| 凹形独立下楼 | 从高外沿下到中央低平台 | 到底 +5 |
| 平地 | 跟随平地速度指令 | 使用步态与跟速等奖励 |

登顶和到底均要求四只脚进入目标区且高度合适，至少两脚有竖向接触力，机身离踏面高度及姿态满足条件，并连续保持 0.30 s。站稳判定读取接触、位置与姿态，允许机器人继续在目标区内走动。奖励按事件只发一次。凸形完整路线先登记登顶、再登记离开平台，最后才能判到底。凹形从高外沿起步，离开外沿后即可完成到底事件。 [权重与奖励注册](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py#L79) · [奖励事件](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py#L52)

## 训练上优先检查的阶段

保留两类终点奖励和当前权重作为对照。上楼平时主要有水平推进、摆腿时间和足底净空奖励。下楼还有每只脚新踏面承重的中间奖励。若回放显示到达立板后抬脚但踩不上或站不住，可单独试上楼首次踩住更高踏面时给小额奖励，以足端下方的实际踏面高度、接触力和每脚历史阶数判断。若回放显示已经走进目标区却未触发事件，分别统计四足位置、高度、承重和持续时间，再检查哪条边界过严。平地对角步态和机身稳定项先沿用基线。当前其中若干项按整个楼梯地块降权，连起步平地也受影响。需要更稳定的过渡步态时，可单独比较按路线具体阶段切换权重的效果。

固定评估表明 10 帧终点独立上楼 0/180，18 cm 凹形下楼 10/18。旧 `model_11000.pt` 在 18 cm 凸形完整路线有 8/18 登顶、0/18 完成全程。说明现有事件在两种几何上都能触发，未说明其他失败回合在哪一级中断。应分别记录首阶承重、最高一级、目标区到达、成功事件和稳定到底。若目标扩展为凹形下到底后再从另一侧爬出，需新增后半程，并将最后的登顶或出坑设为完成事件，同时改进度、终止和课程条件。 [固定评估](ppo_pyramid_history10_eval_2026-12-03.md#固定场景结果) · [奖励与采样复核](ppo_stair_training_budget_review_2026-12-03.md#上楼奖励和有效样本)

## 验证

2026-12-04 在本机 `env_isaaclab` 的 Python 3.11 执行 `python -m unittest discover -s imgo2_rl/tests -p 'test_stair*.py' -v`，36 项通过，覆盖凸形完整与凹形下楼的区别、单次奖励、凸形全程先到顶再到底以及仅上楼成功终止。使用模拟状态和 CPU 几何测试，实际轨迹还需在 Isaac Lab 回放后评估。本轮为奖励复核，训练代码无修复。

## 奖励源码注释

2026-12-04 在楼梯任务的 `rewards.py` 添加中文注释，标明权重配置入口、每控制步的时间缩放、各项的启用范围、机身高度参考面以及逐足承重和净空的计算。用 `env_isaaclab` 的 Python 3.11 比较修改前后的 AST 和代码 token，结果一致，语法编译通过，原有 36 项楼梯 CPU 测试再次通过。逐阶仿真轨迹与训练效果仍按上述验证条件跟踪。工作基于本机现有文件，Git 元数据只读使 `git pull --ff-only` 未能刷新。 [楼梯奖励函数](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py)

## 与正常行走的奖励对照

以下权重是当前源码配置。独立平地任务继承 Rough 权重，改用预设平面高度。楼梯任务继承 Rough 后对平地和楼梯一起重写部分配置，再按地块切换部分项。历史 checkpoint 的实际训练权重以各自保存的参数为准。 [Rough 配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/rough_env_cfg.py#L136) · [平地配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/base_move/flat_env_cfg.py#L7) · [楼梯配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py#L13)

| 项 | Rough | 楼梯任务平地 | 楼梯地块 |
|---|---|---|---|
| 目标机身高度与惩罚权重 | 0.30 m，−16 | 0.33 m，−35，射线参考 | 0.33 m，−35，承重脚下平均踏面参考 |
| 水平姿态、规则摆动足高度 | −5、−4 | −5、−4 | 两项为 0 |
| 竖向速度、横滚/俯仰角速度 | −5、−0.05 | −4、−1 | −0.8、−1 |
| 对角关节角度差、四足腾空和接触时长方差 | −1、−5 | −0.4、−4 | −0.08、−0.8 |
| 普通腾空时间 | +1.6，阈值 0.50 s | +1.2，阈值 0.50 s | 凸形首阶前 45 cm 以外的接近段仍用 +1.2，台阶和平台关闭 |

**平地步态待验**。共用 `feet_air_time` 在接地时计算 `腾空秒数 − 0.50`。CPU 算例的 0.20 s 摆动给原始值 −0.30，乘 1.2 和 0.02 s 后为 −0.0072。该公式会偏向更长摆动，当前没有相同初始策略、采样量和场景的训练对照来判定影响。`joint_mirror` 比较 `FR/RL` 和 `FL/RR` 中成对的大腿、小腿关节角，足时方差比较每只脚最近一段摆动与支撑的持续时间。两项都未直接编码对角脚触地时差。固定评估的对角脚落地时差从旧策略的 21.4 ms 到 10 帧终点的 89.6 ms，机身高度标准差同时从 6.62 mm 到 3.20 mm。检查时将触地时序与机身晃动分别统计。 [共用腾空奖励](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/mdp/rewards.py#L356) · [平地固定评估](ppo_pyramid_history10_eval_2026-12-03.md#平地步态)

**上楼落脚待验**。摆腿奖励在接地时按上一段腾空时间计分，0.12 s 以下为零，0.30 s 封顶。在 0.02 s 控制步下，单脚最高 `0.8 × 0.02 = 0.016`。净空奖励评价向前摆动的足底在近立板时抬起多少，给分可以发生在抬脚阶段，摆腿落地项也可以在原踏面触发。下楼奖励在 8 cm 起检测更低踏面的承重，每只脚同一新阶得 `0.4 / 4 = 0.10`，函数用 `1 / step_dt` 抵消时间缩放。两个数字只对比各自单次事件，回报规模还受净空项和触发次数影响。要判断是否补项，先记录逐级碰撞、越过立板、落在新踏面以及实际承重，然后做单因素对照。 [楼梯奖励函数](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py#L114)

2026-12-04 用 `env_isaaclab` 的 Python 3.11 复算共用腾空项和楼梯事件分值，36 项楼梯 CPU 测试通过。本轮复核依据为源码和已有结果。训练收益仍需相同初始权重和固定场景的实跑对照。本机 `.git/FETCH_HEAD` 只读，复核基于当前工作区。

## 金字塔路线与对角步间隔

当前金字塔的高度查询用 `max(abs(x - center_x), abs(y))` 确定方形踏面，同时任务按 `+X` 中线行走。`in_route` 的默认横向半宽是 `min(2.4/2 - 0.15, 2.0/2 - 0.15) = 0.85 m`。在此走廊内，平台外的各级立板由 X 决定，因此上楼净空、下楼踏面计分和进度的 X 判定与当前路线匹配。进度奖励按 base 的 Y 判断，终点还检查四足 Y，越道会触发终止。如果改为从金字塔任意一面接近并通过，需要同步修改指令方向、进度和踏面边界、成功区及终止。 [路线元数据](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/geometry.py#L97) · [路线指令](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/commands.py#L21) · [越线判定](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/terminations.py#L7)

环境按当前地形行列读取 `state.geometry`，`state.stairs` 取这一格的 `is_stairs` 标记。按地块缩放的平地惩罚覆盖整个地块，凸形起步平地同样被视为楼梯地块。部分专用奖励另加阶段掩码，例如在首阶前 45 cm 切换摆腿项。地块标记用于环境侧，Actor 观测组不包含这个布尔值。 [地块与高度查询](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/state.py#L49) · [步态权重和摆腿切换](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py#L179)

平地把 FL/RR 记成 A，FR/RL 记成 B。有两类独立的时间误差：同组两脚的触地时差和 A/B 交替触地的间隔波动。现有评估脚本已计算交替间隔的变异系数，数值见固定评估。若做奖励对照，先只在稳定指令下的平地启用，以足端接触在每个环境记录触地时间。配对确认后取组内两脚的时间中点，用相邻交替间隔之差除以两间隔之和，对连续间隔的突变施加软惩罚，并复核对角落脚匹配率。该项的实际影响需要固定相同初始权重、地形、命令和训练预算的短训验证。若希望约束楼梯前后的平坦段，另用任务几何定义接近和离开阶段。 [固定评估](ppo_pyramid_history10_eval_2026-12-03.md#平地步态)

2026-12-04 从原有 JSON 核对交替间隔指标和样本数，使用当前 `diagonal_timing` 函数在合成序列中验证同组完全同步也可有不等的交替间隔。`env_isaaclab` Python 3.11 的 36 项楼梯 CPU 测试通过，训练代码无修复。

## 是否复用现有对角步奖励

共用配置有 `feet_gait`，其 `GaitReward` 比较同组脚当前的腾空和接触计时，并希望一组的触地与另一组的腾空同步。该项当前权重为 0，楼梯配置初始化后将它移除。直接启用会同时影响两组的触地／腾空重叠和支撑比例。现有评估确认落脚相位不匀，根因仍需受控训练对照。 [现有 `GaitReward`](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/mdp/rewards.py#L173) · [默认注册](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L551)

针对平地直行的时间目标，建议单独增加弱权重的相位奖励，复用现有足端接触数据。对角组的两脚先按触地时刻配对，组时刻取平均。使用完整的 A–B–A 或 B–A–B 交替序列，将中间一步的相对相位 `(t1 - t0) / (t2 - t0)` 与 0.50 比较，同时监测同组配对率和时差。仅在平地稳定行走时启用，排除静止、明显转弯和刚重置的事件。Python 3.10 离线算例验证，0.20/0.20 s 和 0.30/0.30 s 都是半周期，0.08/0.32 s 的相位为 0.20、平方误差为 0.09。训练效果待以相同初始权重、场景和采样量对照验证。本轮未实现该项，Git 元数据只读，复核基于当前工作区。

## 平地对角落脚奖励的实现

2026-12-05 将 `diagonal_footfall` 接入普通 Flat、Rough 及金字塔楼梯 PPO。Flat、Rough 和楼梯任务的平地格有效权重为 −0.50，楼梯格乘 0.20，等效为 −0.10。按地块缩放覆盖楼梯格的接近段与平台。激活条件为水平指令速度 0.15–0.60 m/s、偏航指令绝对值不超过 0.25 rad/s，并排除失败终止。每个回合重置自己的两组落脚记录。四脚腾空由现有奖励间接约束，本轮只实现落脚时序。 [默认项设置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L551) · [楼梯缩放](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py#L73)

用接触传感器记录完成至少 60 ms 腾空后的落脚，在 120 ms 内给同组两脚配对，并以中点作为组落脚时刻。原始惩罚包括组内落脚时差、完整交替周期的半周期误差以及配对超时和交替中断的代价。误差归一化后总项截在 0 到 1，交替相位项为 `(2 × phase - 1)^2`。例如 0.08/0.32 s 的组间隔对应原始相位惩罚 0.36，楼梯缩放后 0.072。按奖励权重与 20 ms 步长计算，该次平地扣 0.0036，楼梯格扣 0.00072。 [奖励源码](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/mdp/rewards.py#L275)

本机 `env_isaaclab` Python 3.11 的 39 项楼梯测试、25 项步态统计测试、改动文件的语法编译均通过。Isaac Lab 成功加载三个正式训练任务的配置，并用合成接触数据经真实 `RewardManager` 验证权重、缩放、足端索引顺序与局部重置。平地和楼梯的 PhysX 场景预览遇到本机 NVIDIA 设备初始化错误，均缺完整控制步的通过标记。实际训练需要在可用仿真环境上对照对角落地时差、交替间隔和楼梯通过率。Git 元数据只读，变更基于本机工作区。 [时序测试](../../imgo2_rl/tests/test_stair_course_runtime.py)

## Rough 短训与回放

2026-12-06 使用本机 `env_isaaclab` Python 3.11，任务 `Imgo2-basemove-rough-ppo`，从 `imgo2_rl/logs/rsl_rl/base_move_rough/2026-11-23_01-35-37/model_8000.pt` 热启动。原始 checkpoint 核对为 45 维 Actor、235 维 Critic。16 环境在 CPU 完成编号 8000、8001 的两次 PPO 更新，奖励表中 `diagonal_footfall` 权重为 −0.50，第二轮记录了非零扣分。首次启动在默认速度调试标记尝试联网加载 `arrow_x.usd` 时退出，使用启动覆盖 `env.commands.base_velocity.debug_vis=false` 后通过，源码未作额外修改。CUDA 在本机当前会话不可用。

随后用同一 checkpoint、种子 42、48 环境和相同 Rough 地形训练两组，每组 40 轮、每轮 24 步。两组均将前进速度指令设为 0.25–0.40 m/s，侧向和偏航指令为 0，关掉静止抽样，重新初始化优化器。除运行标识外，保存的训练参数只在 `diagonal_footfall` 权重上不同。两组 TensorBoard 各有 38 个有限标量标签，更新轮号为 8000–8039。权重 −0.50 的 40 次记录有 38 次非零；权重 0 的记录全为 0。 [本机试验组](../../imgo2_rl/logs/rsl_rl/base_move_rough/2026-12-06_11-56-35_rough_diagonal_trial/) · [本机对照组](../../imgo2_rl/logs/rsl_rl/base_move_rough/2026-12-06_11-59-52_rough_diagonal_control/)

在金字塔评估任务中用种子 8042、难度行 0、三个固定速度 0.25/0.32/0.40 m/s 各回放三份模型，每份 45 场共 135 场。下表用其中 18 个同场景平地回合，按第 1–5 秒统计。 [逐场数据](../../imgo2_rl/logs/rsl_rl/base_move_rough/2026-12-06_11-56-35_rough_diagonal_trial/eval/)

| 平地指标 | 原 8000 | 权重 0，8039 | 权重 −0.50，8039 |
|---|---:|---:|---:|
| 对角同组落地时差 | 16.1 ms | 27.2 ms | 26.1 ms |
| 对角落脚匹配率 | 97.4% | 95.5% | 94.1% |
| 两组交替间隔变异系数 | 0.126 | 0.137 | 0.188 |
| 横滚和俯仰角速度 RMS | 0.266 rad/s | 0.340 rad/s | 0.352 rad/s |
| 前进跟速平均绝对误差 | 0.053 m/s | 0.083 m/s | 0.081 m/s |

原 8000 的平地落脚最同步。权重 −0.50 比权重 0 的同组落地时差略小，交替间隔在三个速度下均更不均匀。这是一个训练种子和一个回放种子的低速短程结果。可用它判断当前配方缺少继续加训的依据。长程、粗糙地形与实机验收均需另行验证。Git 元数据只读，记录基于本机工作区。

## 落脚时序奖励的修正

原项只在足端落脚配对、超时或重复时扣分。持续无有效触地记录可以一直返回零，因而缺少持续形成交替的直接激励。这个源码缺口已用合成序列复核，有待区分其在此前退步中的贡献。

修正版在完整的 A–B–A 或 B–A–B 出现时给正分，同组落地越接近、组间相位越接近半周期，分数越高。分数最多保持一个刚测到的周期；触地组重复、同时落地、配对超时或离开低速直行条件时清除。以真实时间差而非固定步频衡量节奏。普通 Flat、Rough、楼梯 PPO 暂设权重 0，保留 Hydra 正权重覆盖入口，楼梯地块仍乘 0.20。40 项楼梯 CPU 测试通过，覆盖无落脚、均匀／不均匀节奏、到期、重复组及局部重置。 [修正实现](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/mdp/rewards.py#L275)

用 `env.rewards.diagonal_footfall.weight=0.05` 从原 `8000` 重跑 Rough CPU 40 轮。训练种子、48 环境、0.25–0.40 m/s 直行指令与上述零权重对照一致。运行正常结束，38 个标量标签均有限，40 轮有 27 轮记录正回报。使用同一套 45 个固定场景回放。四个策略共有 16 个平地回合可以计算交替间隔变异系数，原 8000 为 0.118，关闭为 0.116，旧扣分版为 0.166，修正版为 0.127。两个额外的修正版平地回合缺足够多的有效交替配对。修正版比旧版更接近目标，当前没有超过零权重对照，默认关闭。旧版问题的运行依据限于单训练种子、三个低速命令的短程对照。 [修正版运行目录](../../imgo2_rl/logs/rsl_rl/base_move_rough/2026-12-06_12-24-30_rough_diagonal_v2/) · [逐场评估](../../imgo2_rl/logs/rsl_rl/base_move_rough/2026-12-06_12-24-30_rough_diagonal_v2/eval/v2_8039.json)

## 楼梯小权重对角步试验

2026-12-10 复用此前 Rough 正奖励试验的 0.05 权重，仅配置到楼梯 PPO。楼梯地块乘 0.20，等效 0.01。普通 Flat 和 Rough 默认仍为 0。此前 Rough 40 轮的 0.05 对照未优于零权重组，因此本次按试验配置处理。

本机 env_isaaclab Python 跑过 43 项楼梯测试和 15 环境两轮 CPU PPO。短训存于 `imgo2_rl/logs/rsl_rl/base_move_rough/2026-12-10_23-49-00_stairs_diagonal_smoke/`。奖励管理器与归档 YAML 核对 0.05 和 0.20 缩放。两轮该项的终端值均显示 0.0000，步态收益还需同初始策略、同预算的零权重对照，并比较对角触地时差、组间交替及上楼通过率。
