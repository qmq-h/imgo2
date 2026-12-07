# PPO 连续上下楼的奖励与课程

> [当前唯一任务的配置、奖励与验证](#当前的凸凹金字塔楼梯任务)。此前的直梯实验和模型编号保留作历史对照，旧任务 ID 属于当时的代码。

本机和服务器新增 `Imgo2-stair-course-ppo`，配套 `Imgo2-stair-course-ppo-play` 固定在 18 cm 十二阶。任务使用专用实验目录 `base_move_stair_course`。原有上楼任务仍使用自己的状态与奖励配置，共用状态入口支持按任务选择子类。

## 一回合从哪里开始

训练网格 10 行、15 列，每格 16 m × 4 m。6 列平地、6 列从楼底开始的连续路线、3 列从顶部平台开始的下楼练习。一个环境在本列内升降级，出生角色和踏面深度随列固定。40%/40%/20% 指地形列的比例，各类型的回合结束频率可以不同。

连续路线沿世界 +X 上楼，经过 2 m 平台，再沿 +X 下同样的阶数，最后走到下方平地。首级两上两下、阶高 4 cm。课程先增加到十二上十二下，再将阶高提高到 8、12、15、18 cm。每回合上限 70 s，控制周期 0.02 s，楼梯前进指令沿用 0.25–0.40 m/s。顶部出生点在平台中心，朝向下楼方向。Actor 仍是 45 维观测和 12 维动作，Critic 仍是 235 维。

[150 格俯视图与 18 cm 侧视剖面](ppo_stair_course_layout_2026-12-01.png)。用本机 `/usr/bin/python3` 和 Matplotlib 从地形配置读取行列与尺寸，直接调用几何函数生成 150 格、1680 个盒体的投影。图中第 9 行的第 7 列与第 13 列使用相同的 0.35 m 踏面深度，标明了两种出生点。已核对平台长 2.00 m、高 2.16 m，最后一个下阶在单格 x=11.70 m。图中圆点是未加扰动的重置参考位置。实际 PhysX 画面与运动验收沿用下文的验证范围。

## 奖励从配置到每一步

`course_env_cfg.py` 固定该任务的基础奖励权重，沿用服务器第二版上楼配方。专项项与应用时机如下。

| 项目 | 权重或实际一次加分 | 生效条件 |
|---|---:|---|
| XY 跟速、偏航跟踪 | 1.5、1.2 | 每个控制步 |
| 楼梯路线推进 | 0.35 | 楼梯走廊内沿 +X 推进，只给本回合首次到达的新前沿计分；后退有小代价 |
| 腾空与足底净空 | 0.8、0.9 | 上行接近或跨越台阶，满足摆动、前摆和支撑条件；登顶后关闭 |
| 登顶 | +2 | 从楼底出发的连续路线，四足上平台并稳定 0.30 s |
| 到底 | +5 | 连续路线完成登顶并离开平台，或从顶部出生离开平台，四足到达下方平地并稳定 0.30 s |

机身高度、足滑、接触力、动作变化等代价继续按步计算。平地保留普通腾空项，水平姿态项按重力投影的 xy 分量平方和计分。下行继续使用平衡与接触相关的通用约束，机身可以随踏面降低。楼梯上的水平姿态惩罚关闭，roll/pitch 角速度代价仍生效。

### 高度查询贯穿上下行

`geometry.py` 用同一组平台边缘、上行踏面和下行踏面生成碰撞箱及任务数据。`StairCourseState.height_at` 在平台结束后按下降踏面降低查询值。18 cm 十二阶路线从平台 2.16 m 降到 1.98 m、1.80 m，最终回到 0 m。

楼梯机身高度项复用现有 [base_height_l2](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py)。它查询支撑脚所在踏面，以平均高度为参考，约束 base 原点相对参考面的高度接近 0.33 m。四足都不支撑时回退到 base 正下方的地面查询。跌倒判定也使用这一完整地形剖面。

这里的支撑脚参考来自第一版楼梯专用分支。原 Rough 8000 轮的 [公共 base_height_l2](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/mdp/rewards.py#L791) 以 base 附近 `height_scanner_base` 的有效向下射线命中高度均值为参考。所有射线无效时回退到环境原点高度。楼梯任务的独立平地格调用这个公共函数，并沿用该射线传感器。纯 Flat PPO 则将 `sensor_cfg` 设为 `None`，直接对比 base 的世界 Z 与目标值。

父类 `Imgo2StairsEnvCfg` 的六行 `.func` 赋值都替换了继承来的处理函数。机身高度在函数内选择射线参考或支撑脚踏面参考。摆动足高度在楼梯格关掉，镜像和四足腾空／支撑方差在楼梯格缩放至 0.2。竖向速度项平方后按地块缩放，省去公共函数的直立度系数。当前连续上下楼子类再把水平姿态函数换为仅平地格计分的版本。

### 登顶和到底各自计分一次

`state.py` 每个控制步更新一次状态。平台与底部判定都检查四足的位置和高度、至少两足承重、机身姿态及离支撑面的高度。下面是原代码中保存事件的两句，两者的 `*_hold_time` 分开累计。

```python
self.platform_event = on_platform & (self.platform_hold_time >= hold_s) & ~self.platform_reached
self.success_event = on_bottom & (self.hold_time >= hold_s) & ~self.success
```

平台通过后，`left_platform` 记录四足离开第一处下降边缘、仍满足支撑条件的时刻。到底判定需要此标志。连续路线需要实际登顶，上方出生回合直接具有进入下降段的资格。两个奖励都用 `rewards.py` 的事件写法。下面是到底奖励的完整函数。

```python
def bottom_success(env):
    event = task_state(env).update().success_event
    return (event & ~env.termination_manager.terminated).float() / env.step_dt
```

Isaac Lab 的 `RewardManager` 还会乘 `weight * step_dt`。因此到底事件的实际单次加分为 `(1 / 0.02) * 5 * 0.02 = 5`。登顶同理为 +2。普通推进项依然按步积分，例如原始推进值为 1 时，单步为 `0.35 * 0.02 = 0.007`。事件与失败同拍时由真实终止掩码挡住。

### 失败和课程结算

机身撞地、翻倒或过低、离开指定走廊，按失败结束。到底后仍可在底部平地继续走，正常离开地块时截断。回合结束时，连续路线和顶部出生各按角色记录完成率，下回合由 `stair_levels` 在本列内升降一级。登顶是连续路线的阶段成绩，升阶需要下到底且回合无失败。

TensorBoard 的课程组附带 `platform_reached_rate`、`left_platform_rate`、`course_success_rate`、`descent_success_rate`。有对应角色结束回合时记录，分高度的验收仍用固定场景。

## 服务器与验证

运行和同步记录在服务器 `/root/Desktop/imgo2/imgo2_rl/logs/stair_course_sync_VOopow/`。新包 7 个文件和共享 `stairs/mdp/state.py` 已逐字节比对，传输包 SHA-256 为 `c45f2b4acd3d76b4ed520c53ce2dea97ccf08043448bd4073fedf984f97d7224`。服务器共享文件的原版本备份随同步日志保留。训练入口沿用服务器已经验证的 `warm_train.py`，通过此作业目录的 `run_warm.sh` 选择新任务和指定的 `model_11000.pt`。

- 本机 `env_isaaclab/bin/python` 的 28 个楼梯 CPU 测试通过，其中新增 5 个覆盖剖面、+2/+5 一次性计分、失败屏蔽、顶部出生角色资格和上行奖励掩码。原上楼静态检查和 Python 编译通过。
- 服务器用 `/opt/conda/envs/isaaclab/bin/python` 执行 18 cm 固定任务，15 环境、32 个真实 PhysX 控制步通过，Actor 形状 `(15, 45)`。原上楼预览任务也复跑 2 环境、16 步通过。64 环境从指定的 11000 轮模型恢复权重，重建优化器，完成编号 11000 和 11001 两次 PPO 更新、3072 个控制步，退出码 0。训练快照的 24 个有效奖励权重与新任务定义吻合。
- 服务器短训目录为 `logs/rsl_rl/base_move_stair_course/2026-12-01_15-25-31_course11000_VOopow_smoke`，相对于服务器 `imgo2_rl`。起始模型的 SHA-256 复核为 `6a19d85cb9b01b03003af617b318773f39ec3504f468ab9b260cf8f758b72044`。

**已完成**。连续地形、分段事件、权重、同步与有界短训。**待确认**。正式训练后的分高度上楼率、过首个下阶比例、下楼率和全程通过率，以及原 11000 策略的平地和上楼表现保留程度。Gazebo 与实机上下楼也待验收。本机 Git 元数据只读，`git pull --ff-only` 无法写入 `.git/FETCH_HEAD`。

## 平地机身抖动与落脚时序核对

用户报告行走中有拖脚观感、机身上下波动和两次落脚之间不均匀，希望在平地提高稳定性而保留楼梯动作自由度。当前源码以整个楼梯地块为掩码。竖向线速度权重在独立平地格为 −4，整块楼梯格（包括接近段、平台和底部平地）乘 0.2，等效 −0.8。对角关节差和四足空中／支撑时长方差也以 0.2 缩放。楼梯格的水平姿态代价关闭。

现有 `joint_mirror` 比较对角腿关节角，`feet_air_time_variance_penalty` 比较四足最近一次空中与支撑时长的离散程度。项目有按触地／腾空时间约束对角配对的 `GaitReward`，当前任务配置未启用。接触相位和步频可分别建模，见 [Walk These Ways](https://proceedings.mlr.press/v205/margolis23a.html)。

拟用独立平地格和楼梯路线的安全水平区定义平地行走掩码，在离台阶边缘的过渡区放松约束。稳定直行时可分开试验两项。第一项仅在该掩码内加大竖向速度代价，例如从平地 −4 试到 −5，保持高度目标 0.33 m。第二项复用对角触地配对，在平地直行时记录两组落脚时刻，分别约束同组触地时差和相邻组触地间隔的变化。节拍参考可取用户认可的 8000 轮模型在相同速度下的实测。整个掩码由训练环境计算，Actor 观测契约保持 45 维。

**已核对**。源码确认竖向速度、镜像和腾空方差的整格掩码及主动项状态。**待确认**。缺少本次回放的 checkpoint 标识及触地、足底净空、机身高度时序。使用相同引擎、速度与初始条件，比较 base 高度标准差、竖向速度 RMS、组内落地时差、组间落地间隔离散度和足滑。支撑脚相对地面滑移与摆动脚净空不足分别统计。候选需同时复测现有上楼和连续路线通过率。第一轮权重微调、实施范围和验证见下节。

## 平地步态权重微调与 11000 轮续训

本次先调整四项现有惩罚，新增幅度只作用于独立平地格。两种楼梯起步角色使用原等效权重，其接近段、平台和底部也沿用楼梯格权重。对角项比较前左与后右、前右与后左的关节角，腾空项比较四足最近的飞行和支撑时长，二者尚未直接约束两组对角腿的落脚时差。

| 奖励项 | 平地旧权重 | 平地新权重 | 楼梯格等效权重 |
|---|---:|---:|---:|
| `joint_mirror` 对角关节角差 | −0.4 | −0.5 | −0.08 |
| `feet_air_time_variance` 腾空与支撑时长方差 | −4 | −4.8 | −0.8 |
| `lin_vel_z_l2` 机身竖向速度 | −4 | −5 | −0.8 |
| `ang_vel_xy_l2` 横滚和俯仰角速度 | −1 | −1.25 | −1 |

权重见 `course_env_cfg.py`，楼梯缩放在 `rewards.py` 中应用。续训用第二版上楼实验的 `model_11000.pt`，该点在原 18 cm 十二阶固定测试中通过 17/18。正式计划为 4096 环境、种子 42、追加 1000 次 PPO 更新，编号 11000–11999，按现有跨任务入口重建优化器。

**已同步并验证**。本机 `/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python` 通过 29 项楼梯 CPU 测试，新增测试覆盖四项权重在平地、连续楼梯和顶部起步的实际张量比例。服务器复核指定 checkpoint 和场景源码哈希，仅同步上下楼任务的 `course_env_cfg.py` 与 `rewards.py`。服务器 `/opt/conda/envs/isaaclab/bin/python` 在 18 cm 场景完成 15 环境 32 个控制步，Actor 形状为 `(15, 45)`。64 环境从原始 11000 轮完成 8 次 PPO 更新，快照核对确认地形配置与前次短训一致，只有四项奖励配置存在预期差异。

**正式续训已完成**。北京时间 2026-12-01 21:14:20 创建正式记录，22:03:07 保存 `model_11999.pt`，作业退出码为 0。TensorBoard 标量复核编号 11000–11999 的 1000 次更新，对应 98,304,000 个控制步。以下路径均相对于服务器 `/root/Desktop/imgo2/imgo2_rl`。

| 用途 | 路径或会话 |
|---|---|
| 输入 checkpoint | `logs/rsl_rl/base_move_stairs_swing/2026-12-01_02-09-50_stairs_from8000_Er8v6e_swing/model_11000.pt` |
| 正式训练记录 | `logs/rsl_rl/base_move_stair_course/2026-12-01_21-14-20_course11000_flat_KI428g` |
| 短训记录 | `logs/rsl_rl/base_move_stair_course/2026-12-01_21-13-53_course11000_flat_KI428g_smoke` |
| 日志、配置校验和服务器源文件备份 | `logs/stair_course11000_flat_KI428g/` |
| tmux 会话 | `imgo2-stair-course11000-flat` |

### 查看服务器轮号

登录训练服务器后，可实时跟随该作业的日志。按 `Ctrl+C` 退出日志查看。

```bash
tail -F /root/Desktop/imgo2/imgo2_rl/logs/stair_course11000_flat_KI428g/train.log
```

只看最后一轮及作业状态时执行下面两条命令。编号 11000–11999 对应本次追加的 1000 轮。

```bash
cd /root/Desktop/imgo2/imgo2_rl
grep -aoE 'Learning iteration [0-9]+/[0-9]+' logs/stair_course11000_flat_KI428g/train.log | tail -1
cat logs/stair_course11000_flat_KI428g/status
```

### 固定评估和加训决定

北京时间 22:29 前完成所有评估。以 8042 和 9067 两个种子、0.25／0.32／0.40 m/s 三档速度测试起点、11500 轮和 11999 轮，每个模型 900 个回合。单回合上限 70 s。完整路线通过要求离开平台后四足到底并稳定，且回合内无失败。用历史独立上楼基准的相同地形、速度和 8042 种子复测两个新模型，并逐条比对 300 个场景标识。首轮评估在同一进程切换第二个种子后退出，后续每个模型与种子独立启动并先保存结果。六个固定场景批次及两份独立上楼复测均已落盘，并按模型哈希核对。 [汇总、分种子结果与曲线](ppo_stair_course_eval_2026-12-01.json)

| 检验 | 11000 起点 | 11500 | 11999 |
|---|---:|---:|---:|
| 完整上下楼，全部高度 | 152/360 | 254/360 | 285/360 |
| 完整上下楼，12 cm | 0/36 | 7/36 | 26/36 |
| 完整上下楼，15 cm | 0/36 | 0/36 | 11/36 |
| 完整路线，18 cm 登顶 | 29/36 | 0/36 | 9/36 |
| 完整路线，18 cm 到底通过 | 0/36 | 0/36 | 1/36 |
| 平台起步下楼，全部高度 | 83/180 | 136/180 | 143/180 |
| 平台起步下楼，18 cm | 0/18 | 0/18 | 0/18 |
| 原独立上楼基准，18 cm | 17/18 | 0/18 | 0/18 |
| 平地前 10 s 跌倒或机身触地 | 0/360 | 1/360 | 0/360 |

| 平地稳态指标，三份模型共同测满的 341 个场景 | 11000 起点 | 11500 | 11999 |
|---|---:|---:|---:|
| 机身横滚与俯仰角速度 RMS，rad/s | 0.295 | 0.262 | 0.240 |
| 机身竖向速度 RMS，m/s | 0.100 | 0.096 | 0.103 |
| 机身高度标准差，mm | 6.60 | 6.37 | 6.49 |
| 同组对角脚落地时差，每回合中位数的均值，ms | 22.1 | 16.3 | 13.1 |
| 交替组落脚间隔变异系数 | 0.136 | 0.129 | 0.146 |
| 平地前向速度 MAE，m/s | 0.046 | 0.055 | 0.041 |
| 支撑足水平滑移速度，m/s | 0.098 | 0.096 | 0.095 |

平地时序和运动量取回合 1–5 s。落脚事件要求连续两步接触，控制周期为 20 ms。11999 的横滚／俯仰速度和同组落脚时差均降低。竖向速度和两组交替节拍离散度有所增加。曲线最后两个 250 轮窗口的平均课程行从 4.57 升到 5.53，完整路线成功信号从 67.7% 降至 64.9%。课程行均值用于辅助判读，分高度表现以固定测试为准。

**本次结束，不追加同配置训练。** 11999 是三个受测点中整体上下楼表现最好的模型，18 cm 的原上楼能力仍以 11000 为首选。若后续要把 18 cm 纳入可靠的完整路线，应专门提高 15–18 cm 样本覆盖并验证上楼能力保留。Gazebo、实机和未见几何尚待验证。本机 Git 元数据只读，`git pull --ff-only` 未能写入 `.git/FETCH_HEAD`。

原始逐回合 JSON、各批次日志、评估入口和 SHA-256 记录保存在服务器作业目录。固定场景入口为 [eval_ppo_stair_course.py](../../imgo2_rl/scripts/tools/eval_ppo_stair_course.py)，已通过语法、落脚时序合成样例及上述 GPU 批次验证。

## 从 Rough 8000 轮重训上楼和下楼

原 11000 轮策略擅长上楼。切到完整路线后，机器人从最低行开始，连续列必须完成下楼才能升阶，登顶的一次性分数也从 5 降到了 2。新增下楼目标接管了一部分训练经验。上一轮最后 250 轮的平均课程行只有 5.53，固定评估显示低中阶进步、18 cm 上行退步。当前数据不能把退步归因于某一个奖励权重。

本次新增入口 `Imgo2-stair-course-from8000-ppo`，从服务器 `logs/rsl_rl/base_move_rough/2026-11-23_01-35-37/model_8000.pt` 加载原始权重，重建 Adam 状态。输入模型 SHA-256 为 `1ef18d9d9e47ff14570402cce4383162d6be441e56c93ead65778a98c1d72ef8`。沿用上楼第二版的并行规模、种子和长度，计划 4096 环境、种子 42、追加 5000 次更新，编号 8000–12999。

| 配置 | 本次设置 |
|---|---|
| 平地竖向速度、横滚／俯仰速度、对角关节、腾空与支撑时长方差 | 回到原上楼第二版的 −4、−1、−0.4、−4 |
| 上楼沿路线推进、落地腾空、足底净空 | 0.35、0.8、0.9 |
| 稳定登顶和下到底 | 各一次 +5，顶部起步只计训练中的下到底事件 |
| 地块角色 | 前 6 列平地，接下来 3 列只上楼、3 列完整上下楼、最后 3 列从平台起步练下楼 |

四组地块复用原几何。三种楼梯角色各覆盖 0.30、0.35、0.40 m 踏面。只上楼的回合四足稳定到顶就结束，成功后在本列升阶。完整路线和平台起步仍以稳定到达底部判定成功。这样上楼的升阶进度可以独立于下楼学习。

**本机检查**。30 项 CPU 测试通过，新测试覆盖上楼列提前结束、登顶和下到底计分隔离、各角色成功率与升阶，以及原连续任务的奖励和几何回归。已同步的六个任务文件在服务器核对原哈希后备份并逐字节比对。

**服务器验证和开跑**。服务器 `/opt/conda/envs/isaaclab/bin/python` 完成 18 cm 的 15 环境 32 步预检，Actor 形状为 `(15, 45)`，上楼列成功截断项已注册。64 环境从原 8000 权重完成 12 次有限 PPO 更新。归档中的四项平地权重及四项原上楼权重与上楼第二版一致，登顶与下到底各 +5。短训日志已记录实际登顶截断。北京时间 22:38:43 启动正式记录，22:39:44 已见第 8012 轮并核对 4096 环境和首份 checkpoint。

| 用途 | 服务器路径或会话 |
|---|---|
| 正式训练 | `logs/rsl_rl/base_move_stair_course_from8000/2026-12-01_22-38-43_course_from8000_zqD0hK` |
| 短训 | `logs/rsl_rl/base_move_stair_course_from8000/2026-12-01_22-38-10_course_from8000_zqD0hK_smoke` |
| 运行、日志与源文件备份 | `logs/stair_course_from8000_zqD0hK/` |
| tmux 会话 | `imgo2-stair-course-from8000` |

服务器根目录为 `/root/Desktop/imgo2/imgo2_rl`。登录服务器后运行下列命令查看实时轮号。

```bash
tail -F /root/Desktop/imgo2/imgo2_rl/logs/stair_course_from8000_zqD0hK/train.log
```

### 5000 轮后的固定评估

北京时间 2026-12-02 02:41:53 保存 `model_12999.pt`，训练以退出码 0 完成。TensorBoard 核对 8000–12999 共 5000 次更新和 15 组有限标量。02:50 完成两组各 450 回合的固定全场评估及原独立上楼的 300 回合复测，速度、出生种子和地形与前次评估一致。逐回合数据保存在服务器 `logs/stair_course_from8000_zqD0hK/`。 [分高度、训练窗口和 SHA-256](ppo_stair_course_from8000_eval_2026-12-02.json)

| 固定检验 | 原上楼 11000 | 从 11000 续训的 11999 | 从 8000 重训的 12999 |
|---|---:|---:|---:|
| 全部高度完整上下楼 | 152/360 | 285/360 | 33/360 |
| 18 cm 独立上楼 | 17/18 | 0/18 | 0/18 |
| 18 cm 连续路线登顶 | 29/36 | 9/36 | 0/36 |
| 18 cm 从平台起步过首阶 | 1/18 | 4/18 | 9/18 |
| 18 cm 从平台起步到底通过 | 0/18 | 0/18 | 2/18 |
| 平地前 10 s 跌倒或触地 | 0/360 | 0/360 | 0/360 |

12999 的 18 cm 连续路线有 34/36 在登顶前跌倒或机身触地。平台起步有 9/18 过了首阶，2/18 稳定到底，下降阶段仍缺少持续成功。共同测满的 341 个平地场景中，12999 的竖向速度 RMS 相比 11999 从 0.103 降至 0.076 m/s，横滚和俯仰角速度从 0.240 升至 0.257 rad/s。最后 500 个训练更新的平均课程行约 6.31，日志的完整路线成功率约 48.9%；在固定全场评估中完整路线通过率为 9.2%。

## 2026-12-02 高阶上下楼奖励调整

从原上楼实验的 `model_11000.pt` 初始化，以独立 18 cm 的 17/18 作为选点依据。沿用平地、专练上楼、完整路线与平台下楼四种角色。新任务 `Imgo2-stair-course-high-ppo` 使用独立实验目录 `base_move_stair_course_high`，按 4096 环境、种子 42、1500 次 PPO 更新安排新一轮，从 11000 开始编号。根据上轮退步的主要阶段采取以下改动。

- 在 15 cm 和 18 cm 稳定登顶时，原一次性 +5 额外加 +2。半数专练上楼环境固定练 18 cm，半数平台起步环境固定分练 15 cm 和 18 cm。其余继续按各角色原有的课程升降。
- 从平台出发或完成登顶后，8 cm 及以上的下降踏面增加落脚承重奖励。一只足跨过边缘、落在踏面高度附近且实际受力时，第一次到达新的下阶记 +0.10。四足各自累计已到达的最深下阶，同一脚反复踩在同一阶或后退不会重复计分。到底的稳定事件仍计 +5。
- 该轮以固定场景的 18 cm 独立上楼、平台下楼和完整路线为验收，并复核平地竖向速度与对角落脚。只在 Isaac Lab 模拟器的训练奖励与重置使用地形高度，策略仍使用原有的 45 维输入。

**已验证**。本机 `/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python` 通过 33 项楼梯 CPU 测试。新增覆盖固定高阶角色与出生位置、登顶额外分只发一次、下楼承重计分、旧踏面防重复、失败屏蔽和局部重置。

**已正式启动**。服务器 `/opt/conda/envs/isaaclab/bin/python` 完成 18 cm 地形 15 环境 32 控制步预检，以及 96 环境从原 11000 轮加载后的 64 次 PPO 更新。短训日志确认两项新增事件奖励均曾实际发放。四个任务源码文件同步前备份并核对哈希。北京时间 02:53:49 创建正式训练记录，02:54:15 核对 4096 环境从正确的原始 checkpoint 完成首轮更新并保存首个模型。

| 用途 | 相对服务器 `/root/Desktop/imgo2/imgo2_rl` 的路径或会话 |
|---|---|
| 正式训练 | `logs/rsl_rl/base_move_stair_course_high/2026-12-02_02-53-49_high_stairs_SFIPXU` |
| 短训 | `logs/rsl_rl/base_move_stair_course_high/2026-12-02_02-52-28_high_stairs_SFIPXU_smoke` |
| 实时日志 | `logs/stair_course_high_SFIPXU/train.log` |
| tmux 会话 | `imgo2-stair-course-high` |

### 高阶训练固定评估

北京时间 2026-12-02 04:08:14 保存 `model_12499.pt`，训练以退出码 0 完成。核对 11000–12499 共 1500 次更新和 17 组有限标量。11:44 完成两组各 450 个固定场景回合和 300 个原独立上楼回合。采用相同地形、种子与速度，终点模型 SHA-256 为 `23d69164105e0ceebb6dd67cc46b82e96348f48979e0a9c4c6889d2564a64944`。原始记录在服务器 `logs/stair_course_high_SFIPXU/`。 [数据与曲线窗口](ppo_stair_course_high_eval_2026-12-02.json)

| 固定检验 | 原上楼 11000 | 早期连续 11999 | 从 8000 重训 12999 | 本轮高阶 12499 |
|---|---:|---:|---:|---:|
| 全高度完整上下楼 | 152/360 | 285/360 | 33/360 | 226/360 |
| 全高度从平台下楼 | 83/180 | 143/180 | 67/180 | 161/180 |
| 12 cm 从平台下楼 | 0/18 | 12/18 | 8/18 | 18/18 |
| 15 cm 从平台下楼 | 0/18 | 5/18 | 3/18 | 13/18 |
| 18 cm 从平台下楼 | 0/18 | 0/18 | 2/18 | 4/18 |
| 18 cm 独立上楼 | 17/18 | 0/18 | 0/18 | 0/18 |
| 18 cm 连续路线登顶 | 29/36 | 9/36 | 0/36 | 0/36 |
| 18 cm 完整上下楼 | 0/36 | 1/36 | 0/36 | 0/36 |
| 平地前 10 s 跌倒或机身触地 | 0/360 | 0/360 | 0/360 | 0/360 |

12499 的完整路线通过数为 4 cm 195/216、8 cm 22/36、12 cm 8/36 和 15 cm 1/36。18 cm 平台起步有 11/18 过首个下阶，4/18 稳定到底。新模型在共同完整测量的 333 个平地回合中，竖向速度 RMS 0.173 m/s、横滚和俯仰角速度 RMS 0.373 rad/s、同组对角脚落地时差 38.9 ms。原 11000 轮同批分别为 0.100 m/s、0.294 rad/s、21.8 ms。平地稳定性通过了跌倒检查，步态和机身晃动指标退步。

**验收结论**。平台下楼取得进展，高阶独立上楼、全程及平地步态仍需改善。本轮仅评估最终模型，中间 checkpoint 和未见地形、Gazebo、实机待验；没有启动下一次训练。本机 Git 元数据只读，`git pull --ff-only` 未能写入 `.git/FETCH_HEAD`。

## 当前的凸凹金字塔楼梯任务

2026-12-02 将 Isaac Lab 的 `stairs/` 和 `stair_course/` 归并到 `stairs/`。唯一楼梯任务 ID 为 `Imgo2-stair-course-ppo`，训练、预览、回放和固定评估使用同一入口。合并保留原高阶金字塔课程的配置，清除旧直梯地形与任务注册。新运行写入 `logs/rsl_rl/base_move_stair_course_pyramid/`，旧直梯实验日志继续作历史对照。[任务注册](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/__init__.py) · [环境配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py)

### 地形与课程

地形固定生成 10 行 × 15 列，每格 16 m × 16 m。**列决定练习种类和踏面深度，行决定难度。** 每种楼梯路线各有 30、35、40 cm 三种踏面深度。两种金字塔的中央平台均为 2 m × 2 m，最高档 12 级、每级 18 cm，累计高差 2.16 m。高度查询使用以格子中心为原点的方形半径 `max(|x|, |y|)`，因此横向位置也会影响足端所在的踏面。[地形配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/terrain.py) · [碰撞和高度参数](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/geometry.py)

| 列索引 | 用途 | 一回合的目标 |
|---|---|---|
| 0–5 | 平地 | 跟踪速度与转向指令 |
| 6–8 | 凸形专练上楼 | 从平地出发，上到中央平台并站稳 |
| 9–11 | 凸形完整路线 | 从平地登顶，穿过平台后从对侧下到底 |
| 12–14 | 凹形专练下楼 | 从高外沿下到中央平台并站稳 |

![最高难度凸凹金字塔楼梯碰撞地形，含斜视、俯视、中心剖面](ppo_pyramid_stairs_preview_2026-12-02.png)

第 0–5 行各为 2、4、6、8、10、12 级 4 cm 台阶。第 6–9 行都是 12 级，依次为 8、12、15、18 cm。普通楼梯环境从第 0 行开始。每回合结束时，完成本列目标且没有真实失败就升一行，否则降一行，保持地形列固定。平地不参与升降。约半数专练上楼的环境在重置时固定到 18 cm，约半数专练下楼的环境固定在 15 或 18 cm，用来保证高阶采样量。完整路线按普通课程升降。 [课程结算](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/curriculums.py) · [固定高阶采样](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/events.py)

### 机器人出生和速度指令

| 场景 | 出生位置与初始姿态 |
|---|---|
| 平地 | 以格子中心 `(8, 8)` 为基准，X 扰动 ±0.15 m、Y 扰动 ±0.50 m，朝向在 ±π 内随机 |
| 凸形两类路线 | 在格子内 `(1, 8)` 的外侧平地起步，X/Y 分别扰动 ±0.15/0.12 m，朝向世界 +X、偏航扰动 ±0.12 rad |
| 凹形下楼 | 在高处外沿中线起步，名义位置距第一处下阶 1 m，机身出生高度加上当地外沿高度，扰动与凸形相同 |

重置时 roll、pitch 与机身线速度、角速度归零，初始关节使用继承的重置事件。平地指令为机身坐标系前后 `−0.8～0.8 m/s`、横向 `−0.4～0.4 m/s`、偏航 `−1～1 rad/s`，约 10% 的采样站停。楼梯只采样 `0.25～0.40 m/s` 前进，横向命令为零，朝向以世界 +X 为目标，每个控制步用朝向误差计算偏航速度并截断到 ±0.5 rad/s。沿路线下楼不需要在顶台掉头。速度幅值每 8 s 重采样，偏航纠偏每 0.02 s 更新。[出生代码](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/events.py) · [命令代码](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/commands.py)

### 奖励和终止

RewardManager 每步累加 `weight × 函数输出 × 0.02 s`。有状态的到达奖励在触发时除以步长，所以下表区分普通权重和一次实际加分。奖励函数根据地图数据和路线阶段决定是否生效，PPO 按同一套更新规则学习。

| 奖励或惩罚 | 当前值与生效条件 |
|---|---|
| 线速度、偏航跟踪 | 权重 +1.5、+1.2。每步比较指令和实际速度 |
| 推进 | +0.35。楼梯走廊内向 +X 到达本回合新位置才给正分，向后移动有小代价 |
| 平地与接近上楼处的腾空 | +1.2，继承腾空时间阈值 0.5 s。进入上楼段后由专用摆腿项接管 |
| 上楼摆腿和足底净空 | +0.8、+0.9。上楼段对有足支撑时的准备摆动、跨边缘净空加分，登顶后停止 |
| 登顶 | 在平台站稳一次 +5。15/18 cm 再加 +2 |
| 下楼承重落脚 | 权重 +0.4。阶高至少 8 cm，足第一次踩到更低一阶并承重时，每只足实际 +0.10 |
| 到底 | 在下方平地或凹形中心站稳一次 +5 |
| 机身高度 | −35。目标为 base 原点离参考面 0.33 m。楼梯参考承重脚对应踏面的平均高度，平地使用 base 附近下射线 |
| 姿态和步态 | 平地/楼梯的竖直速度惩罚为 −4/−0.8，对角关节镜像为 −0.4/−0.08，足端腾空或支撑时间方差为 −4/−0.8。roll/pitch 角速度两边均为 −1。机身水平姿态项 −5、平地足高项 −4，均只在平地格生效 |
| 通用约束 | 足滑 −0.15、动作变化 −0.01、关节偏离 −0.5、加速度 −5e−9、力矩 −2.5e−6、功耗 −2e−5、非预期接触 −0.5、足接触力 −0.025、站停动作 −0.2 |

平台或到底判定要求四足位置进入目标区、至少两足承重、机身高度和姿态符合范围，并持续 0.30 s。专练上楼的回合登顶后结束。完整路线先记登顶，再记录越过首个下阶，最后记到底。基础机身触地、跌倒、越出路线属于失败。成功后越过终点和平地越出地格按正常超时结束。 [奖励函数](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/rewards.py) · [状态与站稳判定](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/state.py) · [终止规则](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/mdp/terminations.py)

### PPO 接口与验证

以凸形全程为例，回合结束后先按成功结果更新难度行，再进入新地块重置，指令管理器给前进速度。每个控制步 Actor 读取 45 维当前观测，输出 12 个关节位置偏移，仿真积分 4 个 0.005 s 物理步。奖励和终止读取足端位置、接触力和地形。Critic 有 235 维输入，含 Actor 的观测项、机身线速度和 187 点地形扫描。正式任务默认 4096 个环境、每回合 70 s、每次 PPO 更新采集 24 步，Runner 默认 1500 轮，配置沿用普通 PPO。[PPO Runner](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/agents/rsl_rl_ppo_cfg.py)

本地 Python 3.11 的 `env_isaaclab` 通过 36 项楼梯测试。标准库工具核对 150 格、1770 个碰撞盒和唯一任务入口，逐格与合并前的金字塔网格、出生原点及角色元数据完全一致。本机 Isaac Lab CPU PhysX 运行 15 环境、18 cm、32 控制步，实际检查 Actor 为 `(15, 45)`、Critic 为 `(15, 235)`，26 个奖励项已注册。下面是预览命令，需按本机安装设置 `IMGO2_ISAACLAB_PYTHON`。显卡训练、分阶高通过率、服务器同步和实机表现待确认。

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/preview_stairs.py \
  --task Imgo2-stair-course-ppo --level 9 --num_envs 15 --steps 32 --headless --device cpu
```

同一任务通过训练入口做小环境检查。本机两轮检查用下列参数，`--device cpu` 选仿真设备，Hydra 的 `agent.device=cpu` 选 PPO 网络设备。训练日志和 checkpoint 在启动时的工作目录下生成。

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/train.py \
  --task Imgo2-stair-course-ppo --num_envs 15 --max_iterations 2 \
  --run_name pyramid_smoke --headless --device cpu agent.device=cpu
```

[固定评估脚本](../../imgo2_rl/scripts/tools/eval_ppo_stair_course.py) 用 `--checkpoint` 指定模型，`--levels` 指定难度行，关闭升降级和高阶重置覆盖，按专练上楼、完整路线、专练下楼和平地分别输出。CPU 上从零完成两轮 PPO 后，用生成的 checkpoint 跑了 18 cm 档的 45 个有界评估回合（每回合上限 0.1 s），验证读档、推理和结果写入。[play.py](../../imgo2_rl/scripts/rl_lab/ppo/play.py) 成功导出 TorchScript 与 ONNX，64 条 45 维确定性输入的 TorchScript 动作与 checkpoint Actor 完全一致，ONNX 结构检查通过，部署 LibTorch 能读取并输出 12 维动作。这些检查验证训练和工具链，分高度完整通过率仍待评估。本轮未写入训练服务器和部署策略目录，旧任务目录在本机工作区已移除，合并前文件已临时备份。Git 更新因本机 `.git/FETCH_HEAD` 只读未完成。

### 10 帧观测 PPO 对照

单一任务 `Imgo2-stair-course-ppo` 默认仍用 45 维单帧 Actor。将 `env.observations.policy.history_length` 设为 10 后，Isaac Lab 为每个环境缓存当前帧和前 9 帧，每个观测项内部按从旧到新展平。每帧含 IMU 角速度、投影重力、速度指令、12 个关节位置、12 个关节速度和 12 个上一动作。Actor 输入为 450 维，覆盖约 180 ms。Critic 仍读 235 维，Actor 仍输出 12 维动作。对照沿用同一张金字塔地图、出生逻辑、指令、奖励和普通 PPO。 [楼梯观测配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/stairs_env_cfg.py)

在仓库根目录运行以下 CPU 短训。给 10 帧实验指定独立的 `agent.experiment_name`，便于分开查看曲线和选择 checkpoint。单帧对照省略这两个历史实验的覆盖项即可。

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/train.py \
  --task Imgo2-stair-course-ppo --num_envs 15 --max_iterations 2 \
  --seed 42 --run_name hist10_smoke --headless --device cpu agent.device=cpu \
  env.observations.policy.history_length=10 agent.experiment_name=base_move_stair_course_pyramid_hist10
```

- 场景预览用 `preview_stairs.py --history-length 10`，固定档位可再加 `--level 9`。
- 官方 `play.py` 回放和导出时传同一个 `env.observations.policy.history_length=10`，用 `--checkpoint` 指向这次训练的模型。正式导出的文件接收展平后的 450 维输入。
- 固定评估用 `eval_ppo_stair_course.py --history-length 10`。测试速度下发后用首帧重新填充历史，确保第一次动作也看到指定速度。输出 JSON 会记录 `actor_history_length`。
- 旧 45 维 Actor 的输入层尺寸不同，直接训 10 帧版可从零开始。使用旧权重初始化还需要专门的输入层映射。接入现有 ROS/Gazebo 部署时，需要复核观测项拼接顺序、重置填充和推理输入宽度。

本机 Isaac Lab / RSL-RL 5.0.1 验证通过。36 项楼梯离线测试通过，15 个环境从零完成两轮 CPU PPO。单帧与 10 帧均完成 18 cm 场景的 32 步预览，10 帧预览加载本次导出的策略。仿真检查确认动作按从旧到新排列，单个环境重置时清空该环境的旧动作，其他环境的历史保留。固定评估读取该 checkpoint 并写出 45 条有界结果。TorchScript 在 64 条固定输入上与 checkpoint Actor 动作完全一致，ONNX 结构检查和部署 LibTorch 的 450→12 维加载测试通过。

### 2026-12-03 服务器同步与正式开训

服务器 `/root/Desktop/imgo2` 已同步 16 个楼梯任务和工具文件。传输包 SHA-256 为 `a509f7b5e63a318a63b617e18c473cacd1ef2150bc132cedcfe5f981faa29b7c`，上传后逐个核对内容。旧楼梯包及被替换工具移入作业备份，额外核对 68 个范围外源码文件的哈希一致，包含服务器已有的训练脚本和启动器。用服务器 `/opt/conda/envs/isaaclab/bin/python`（Isaac Lab 2.3.2.post1、RSL-RL 3.0.1）和 RTX 4090 完成 18 cm 场景的 15 环境 32 步，以及 64 环境、4 次 PPO 更新。短训终点 checkpoint 有限，Actor 首层为 `[512, 450]`，Critic 首层为 `[512, 235]`。

正式训练北京时间 **00:13:04** 创建。用唯一任务 `Imgo2-stair-course-ppo`，4096 环境、种子 42、1500 次 PPO 更新，Actor 用 10 帧。此版从随机权重初始化，45 维旧 Actor 的相关实验继续保留作对照。首个 `model_0.pt` 和 TensorBoard 事件文件已写入。北京时间 **00:22:06** 运行日志到第 **157/1500** 轮，最新保存 `model_100.pt`，已核对正式环境数和 Actor/Critic 输入维数。

| 用途 | 相对服务器 `/root/Desktop/imgo2/imgo2_rl` 的路径或会话 |
|---|---|
| 正式训练 | `logs/rsl_rl/base_move_stair_course_pyramid_hist10/2026-12-03_00-13-04_hist10_mSv46A` |
| GPU 短训 | `logs/rsl_rl/base_move_stair_course_pyramid_hist10/2026-12-03_00-12-38_hist10_mSv46A_smoke` |
| 实时日志 | `logs/stair_hist10_mSv46A/train.log` |
| 源码与备份 | `logs/stair_hist10_mSv46A/` |
| tmux | `imgo2-stair-hist10` |

训练于 01:34:30 正常完成，终点、中期和旧单帧模型的 2700 个固定场景回合已验证。分高度通过率、平地步态与兼容修复见[10 帧训练验收](ppo_pyramid_history10_eval_2026-12-03.md)。
