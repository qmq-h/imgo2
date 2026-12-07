# PPO 平地与上楼混合任务：奖励改法与参考源码

核对日期：2026-11-30。本文保存PPO上楼的方案讨论、奖励依据与参考源码：多种阶高、最高约18 cm，部署只用IMU/关节反馈，并保留平地行走。

> 同日实施更新：用户已授权构建，独立`velocity/stairs/`（含`mdp/`目录）及三个任务已落地，23项离线检查通过；实际Isaac启动/短训未通过。**当前代码、命令与状态统一见[项目实现记录](ppo_stairs_project_2026-11-30.md)**。下文“拟议／尚未实现”和单个`mdp.py`建议均为实施前讨论，不能作为当前项目状态；推进奖励的实际实现也已改为历史最远位置，避免往复刷分。

> 同日最新范围：用户希望增加阶数、模拟连续上楼。下方两阶保留为低难度调试样例，最终场景建议先覆盖10–12阶，阶数可配置；不把每阶高度同时提高。任务目录建议改为`velocity/stairs/`，取代此前放在`base_move/`的初步文件建议，详见“连续多阶与目录划分”。

## 结论、已完成与待完成

先复用 PPO、45维 Actor 和现有动作接口，新增独立的平地/上楼任务。优先改地形/出生点/指令、课程与不适合登阶的强约束；保留通用速度跟踪、动作平滑、能耗/滑移约束。**不需要先设计一大套全新的楼梯奖励**。首轮可对照“只用行走奖励”与“增加推进/成功事件”，确认具体失败后再加摆动足净空。

**已修复：无生产代码修复。已完成：** 现有奖励源码与 Isaac Lab 2.3.2、legged_gym、Robot Parkour Learning 作者源码核对；明确新增项的含义、奖励时间单位和实施顺序；静态检查现有配置并核算示例。

**待修复／待确认：** PPO-STAIR18-01 仍开放；楼梯尺寸/平台与阶数最终确定、动作/碰撞/负载力矩可达性、独立任务及奖励状态实现、reset/成功/失败/课程、小环境构造与短训、分高度通行率和平地保留、跨引擎/实机。本文数值均为候选或解析示例，不能写成训练已验证配方。每一级不等高仍不是默认需求。

Git pull 因 `.git/FETCH_HEAD` 只读失败，本地工作树原有改动保留，未提交或推送。具体任务模块拆分统一见[既有实施清单](ppo_18cm_stairs_route_2026-11-13.md#代码修改清单同日补充尚未实施)，本记录只展开本轮奖励设计。

## 先区分任务目标与动作约束

速度跟踪表达“按指令走”；登顶目标表达“走完整段楼梯”；抬脚、姿态和能耗项用于限制实现方式。总奖励可理解为：

```text
reward = 现有跟速/转向项
       + 楼梯上的沿路线推进（按需）
       + 一次性完整登顶事件（新增）
       - 滑移、动作剧烈变化、碰撞、过载等代价
       - 按平地/楼梯分别处理的姿态、足高和步态代价
```

速度跟踪已经能提供前进动机，不是完全缺少“登阶驱动力”。当前 upright、vy/wz指令均为0时，vx指令=.3 m/s但实际停住，`1.5*exp(-.3²/.25)=1.0465`；完美跟速为1.5。yaw静止跟踪另外可得2，因此仅这两项停住仍约3.0465、正确前进3.5（RewardManager乘dt前）。这是解析示例，不含其他奖励，也不代表本轮实测策略停滞；说明平均总reward高不一定意味着通过楼梯。推进与成功统计能把“没摔、但停在首阶前”和真正通行分开。

## 首轮环境应该是什么

- 起步场景采用直线等高楼梯，按此前目标先做2阶、30–40 cm踏面及足够长的顶部平台。平地环境单独保留，首轮可用平地约40%、上楼约60%作为初值，不称为最优比例。
- 上楼从底部平地出生，初期朝楼梯轴向、小距离/角度扰动；不要继续用全范围xy±1 m、yaw±π的随机出生代替专项分布。
- 楼梯初期指令沿轴前进，候选.25–.40 m/s；平地继续包含前后走、左右转、弧线和站停。若要用.1–.2 m/s，先将当前平移范数≤.2会清零的死区改成任务参数。
- 先4–8 cm，按成功率逐步开放10–12、14–15、18 cm；始终混合低阶和平地。评测显式包含精确18 cm，不依赖随机最高难度恰好命中端点。
- 场景应完整覆盖“接近首阶—登阶—进入平台—继续行走”；训练场景不得只出生在台阶顶上。先上楼，已有下楼目标后续单独验收，不从上楼成功推断下楼。
- Actor仍只用当前45维本体观测，Critic、奖励/reset/课程可以使用仿真地形真值；不要把楼梯高度、障碍类型标志或未来落脚点暗中加到部署输入。

## 同日补充：楼梯场景如何接入

用户进一步询问如何添加训练场景。训练地形链路是`velocity_env_cfg.py:MySceneCfg.terrain`中的`TerrainImporterCfg` → `terrain_generator` → `sub_terrains`中的地形函数，并非读取部署用Gazebo world。现有rough已包含金字塔楼梯；本机`pyramid_stairs_terrain()`返回顶部平台origin，直接沿用默认reset与随机yaw不能保证练习从底部上楼。只扩大原地形的阶高范围不解决出生方向问题。

**推荐先新增项目内的直线两阶地形。** 地块候选8×4 m，楼梯宽2.4 m，第一处立面x=2 m，第一踏面深.35 m，第二立面x=2.35 m；第二级延长到地块末端，作为顶部行走平台。出生点示例在x=1 m、y=2 m、地面z=0，距离首阶1 m。阶高h按difficulty从.04插值到.18 m，顶面高度2h，恰好两次抬升；左右留出的地面不应成为绕行成功路径，后续走廊失败/成功判据必须约束。

纯几何核心如下。**这是文档中的候选生成函数，尚未作为生产模块接入或注册成任务**；配置类、reset、命令和课程仍需实现。

```python
import numpy as np
import trimesh

def straight_stairs_terrain(difficulty, cfg):
    length, width = cfg.size
    h_min, h_max = cfg.step_height_range
    h = h_min + difficulty * (h_max - h_min)
    x0 = cfg.approach_length
    depth = cfg.step_depth
    stair_width = cfg.stair_width
    count = cfg.num_steps
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("num_steps must be a positive integer")
    if not 0 <= difficulty <= 1 or not 0 < h_min <= h_max:
        raise ValueError("invalid stair height or difficulty")
    if not (0 < cfg.spawn_x < x0 and 0 < stair_width <= width and depth > 0):
        raise ValueError("invalid spawn position, stair width or tread depth")
    if x0 + count * depth >= length:
        raise ValueError("terrain must include space for stairs and top platform")

    def box(extents, center):
        mesh = trimesh.creation.box(extents=extents)
        mesh.apply_translation(center)
        return mesh

    meshes = [box((length, width, .2), (length / 2, width / 2, -.1))]
    for index in range(count):
        start = x0 + index * depth
        end = start + depth if index < count - 1 else length
        top = (index + 1) * h
        meshes.append(box((end - start, stair_width, top),
                          ((start + end) / 2, width / 2, top / 2)))
    origin = np.array([cfg.spawn_x, width / 2, 0.0])
    return meshes, origin
```

两阶调试候选参数为`size=(8,4)`、`num_steps=2`、`approach_length=2`、`step_depth=.35`、`stair_width=2.4`、`spawn_x=1`、`step_height_range=(.04,.18)`。同日后续已把文档函数扩展为任意正整数阶数，并增加尺寸检查；最后一级延长为平台。每块楼梯内固定h，不同地块覆盖不同h；每一级不等高需另行扩展。函数采用子地形[0,L]×[0,W]坐标，返回下方平地origin；Isaac Lab生成器会统一平移网格和origin，不要再自行叠加env_origin。额外路线/台阶边缘元数据另行维护，不能给标准函数增加第三个返回值。

新增`StraightStairsTerrainCfg(SubTerrainBaseCfg)`，其`function`指向上述函数，并声明阶高、踏面、宽度、接近平地和出生位置参数。在拟议`Imgo2StairsEnvCfg(Imgo2RoughEnvCfg)`里，**先调用父类`super().__post_init__()`，再替换terrain_generator**，原因是rough父类会访问旧字典中的`boxes/random_rough/pyramid_stairs_inv`等键。混合生成器的sub_terrains应包含`MeshPlaneTerrainCfg(proportion=.4)`与自定义楼梯配置`proportion=.6`；preview先小规模，正式训练规模另定。

同时修改三项，地形才能成为上楼任务：

1. reset围绕返回的下方origin放机器人，根高度加模型默认出生高度并留合理足底余量，初期yaw≈0；不能用top平台origin，也不能直接把root z设成地面0。混合平地环境以后恢复更广朝向。
2. 楼梯环境指令初期body vx=.25–.40、vy/wz=0，后续增加接近角；平地保留单独指令分布。若要对楼梯轴向纠偏，heading目标要用世界楼梯方向；body vx为正本身不保证朝向长期正确。
3. 首轮场景预览可以固定低阶高并关闭自动升降级，先检查网格、出生、射线和碰撞。正式专项应按登阶成功升降级；默认`terrain_levels_vel`按走远距离判定，不能直接当作两阶成功课程。最高18 cm需独立精确测试。

本节初稿建议放在`base_move/`，已随连续多阶需求更新为下节的`velocity/stairs/`独立包；成功/失败与课程统一由新任务接入。新文件和新任务目前尚不存在，不能直接运行拟议任务名。旧PPO环境、机器人资产和部署world不改。

本轮以env_isaaclab Python3.11的numpy/trimesh离线执行了文档几何函数，核对4/8/12/18 cm样例的两次立面、顶面高度和出生点；这只证明网格构造数值，不证明Isaac加载、PhysX碰撞或训练已通过。[官方地形API](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.terrains.html)及[生成器坐标变换源码](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/terrains/terrain_generator.py)在2026-11-30访问核对，本机安装树也独立核对。

## 同日补充：连续多阶与目录划分

用户希望增加楼梯阶数，模拟连续上楼，理解为提高总爬升而非提高单阶上限。建议把`num_steps`作为独立参数，最终首批评测覆盖10–12阶；低阶数仍用于调试和训练课程，原先两阶不是算法或场景上限。每阶仍先在4–18 cm范围研究，18 cm物理可达性仍待验证。

| 阶数 | 每阶18 cm时累计爬升 | 初步用途 |
|---|---:|---|
| 2 | .36 m | 网格/reset/接触调试 |
| 6 | 1.08 m | 中间连续登阶 |
| 10 | 1.80 m | 首批长楼梯评测候选 |
| 12 | 2.16 m | 首批长楼梯评测候选 |

可先固定低阶高增加阶数，再在固定阶数上提高阶高；最后混合两者，避免一开始同时增加高度、阶数和接近角。训练按低阶/少阶到长楼梯推进，每阶段保留平地及已学任务。完整回合从底部起步用于最终评测；训练时如增加楼梯中段出生作辅助课程，必须按局部实际地面高度和姿态重置，并单独统计，不冒充完整上楼成功。

**阶数变化的配套影响：**

- 水平尺寸预留`approach_length + num_steps*step_depth + platform_length`。例如2 m接近平地、12阶×.35 m、额外2 m顶部平台，地块长度8.2 m；其中最后一级踏面与平台连续。配置可向上留余量，不要固定8 m后继续无界增加阶数。
- 回合时长由出生到终点的水平距离/实际平均速度加停顿裕量估计。示例1 m出生到首阶+12×.35 m+1 m顶端通行，按水平.3 m/s约20.7 s，尚未加触阶停顿；当前公共默认20 s不宜直接沿用。可把30–40 s作为这一场景的待验证初值，评测以实际平均速度校准，不能拿速度指令当已实现速度。
- 一次登顶奖励更迟、更稀疏；保留连续跟速/推进，可增加只发一次的沿途进度里程碑，避免反复踏回同一级刷奖励。中间级不能要求“四足同时在同一踏面”，因为踏面可能短于机器人前后足跨度；顶端四足进入安全平台的最终判据仍保留。
- 默认距离课程不保证真正爬完整段，长场景需要实际通行判据、每环境路线边界和越阶计数。终点平台、进入平台后的行走及失败原因分别统计。
- 固定世界高度不能作为整条楼梯机身参考；仍应使用脚下局部地面/支撑面。网格数量随阶数增加，但增加静态台阶无需给每一级增加可动刚体或传感器；实际GPU开销需场景加载测量，不预先承诺不变。

**建议新增`velocity/stairs/`独立任务包。** 该建议按任务范围扩大而更新，取代此前把两个文件塞进`base_move/`的临时方案。代码新目录不受“docs不新建主题目录”限制；此处仍是同一monorepo，不建子README。

路径根为`imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/`。初期保持最小拆分即可：

```text
velocity/
├── velocity_env_cfg.py        # 已有公共父配置
├── mdp/                       # 已有通用奖励/观测，继续复用
├── base_move/                 # 已有PPO/AMP/HIM任务
└── stairs/                    # 拟议新增，当前尚不存在
    ├── __init__.py            # 注册独立楼梯任务
    ├── stairs_env_cfg.py      # 场景/观测/动作/奖励/终止/课程配置
    ├── terrain.py             # 多阶网格与SubTerrain配置类
    ├── mdp.py                 # 楼梯专用reset、命令、奖励、成功/课程
    └── agents/
        ├── __init__.py
        └── rsl_rl_ppo_cfg.py  # 楼梯实验参数与日志名
```

`stairs/mdp.py`只放楼梯专用行为，从现有`velocity/mdp/`显式复用通用函数；后续代码较多时再拆成`stairs/mdp/`包。`stairs_env_cfg.py`可继承现有`Imgo2RoughEnvCfg`，按前节顺序替换地形配置，先保留45维Actor与现有动作接口，避免复制整套公共环境。训练和正式导出继续使用已有`imgo2_rl/scripts/rl_lab/ppo/train.py/play.py`，无需复制算法或另建一套训练框架。

本轮实读`tasks/__init__.py`确认项目使用`import_packages`发现任务子包，已有`base_move/height_move/handstand`通过各自`__init__.py`注册Gym任务。新目录需具备包入口，注册键、env_cfg和agent_cfg指向新包；源码结构可行不等于已通过实际运行时枚举。独立实验名还要处理从旧PPO实验目录寻找warm-start源checkpoint的已知边界，见既有实施清单。

同日补充验证：文档中的多阶网格函数对2/6/10/12阶×4/8/12/18 cm共16组参数离线生成，检查网格数量、各踏面x边界/顶高、出生点和每个盒子封闭性；无效阶数/尺寸也检查拒绝。所有结果仅验证几何示例，**新目录/注册/reset/奖励仍未实现，未启动Isaac或训练**。

## 新增奖励的最小方案

### A. 沿路线推进：可选的稠密辅助项

让s表示机器人沿预定楼梯轴线的位置，必须配合路线走廊、正常姿态和越阶约束，避免绕到楼梯侧面刷前进距离。一个候选归一化形式为：

```python
# 数学示意；s与previous_s要由新任务按每个环境维护，当前没有此接口。
progress = clamp((s - previous_s) / (step_dt * reference_speed), -1, 1)
progress *= on_stairs_route & upright
```

正向前进给正值，退回给负值；不要只保留正向增量，让前后往复重复得分。速度裁剪、路段起终点、reset后缓存和侧向边界须一致定义。可以先试权重0.25–0.5，低于现有xy跟速1.5；该范围是设计初值，需看实际贡献。它与跟速有重叠，不必默认强加；没有前进停滞时可以先不用。

### B. 完整登顶事件：新增任务成绩与小额辅助奖励

成功不能只用base变高或前腿站上去。候选判据为：四足全部越过最后一级边缘并进入顶部安全区域，身体处于正常支撑高度、没有严重机身碰撞或失稳，保持一小段时间。依旧前进时可在平台稳定行走，不要求速度指令非零时原地站住。

每环境每回合只发一次事件并清理reset状态。成功后留出平台行走采样，不必立即结束episode。登顶率单独统计；站在首阶前、跳起瞬间和timeout都不算成功。

本机`RewardManager.compute()`统一执行`raw_term * weight * step_dt`。因此若事件函数只返1、weight=5，策略周期.02 s时实际仅+0.1。若希望一次成功实际+5，可令函数返回`event / step_dt`且weight=5，或将普通event权重设为250；只能选一种方式补偿，不能重复。+5是说明单位的候选，不是已调好的最优奖励。稀疏成功项不能独自替代稠密跟速/推进。

如果要求登顶自动停住，部署指令源需相应发零指令；仿真用地形元数据自动切指令，不代表45维盲走Actor部署时知道终点。

### C. 脚端净空：确认持续踢阶后再增加

训练期可根据台阶几何定义待跨边缘和目标落脚面。在摆动阶段、确实经过相应边缘时，惩罚足端最低碰撞表面低于“该边缘/落脚面高度+小余量”的缺口，例如：

```text
clearance_cost = swing_and_crossing_mask × relu(required_height - foot_collision_bottom_z)²
```

必须明确足底碰撞几何、哪一级台阶、有效落脚面和跨边缘时刻；支撑脚不应用摆动净空代价。抬得超过最低要求后缺口为0，不再额外奖励越抬越高。2–4 cm可作首个待验证净空余量，不能与18 cm阶高相混淆。

不要直接启用当前`feet_height()`来做该项：它比较世界系绝对foot link z和固定target，不会减去脚下地形；在高平台上会产生错误参考。`feet_height_body()`则是机身系足高代价，同样不等于相对落脚面净空。当前这两者的区别需保留。

也不建议用纯“base世界高度上升”奖励或无条件奖励抬脚：它们可能鼓励原地弹跳、高抬腿，而不保证通过楼梯。

## 现有奖励怎么处理

以当前`base_move/rough_env_cfg.py`为准。以下为消融候选，**不是要求一口气改完全部参数**；同一轮优先只改一组，保持其他项和起点一致。

| 项目 | 当前值/含义 | 平地 | 楼梯区域候选 |
|---|---|---|---|
| `track_lin_vel_xy_exp` | 1.5 | 保留 | 保留为主目标；明确body frame速度与路线方向的关系 |
| `track_ang_vel_z_exp` | 2 | 保留 | 先保留，初期yaw指令0、朝向沿楼梯轴；偏离路线另记 |
| `feet_height_body` | −4，机身系目标−.23 m | 保留 | 第一组消融可先关闭这一固定高度约束；绝不是把目标改成+.18 |
| `flat_orientation_l2` | −5，同时限制roll/pitch | 保留 | 保留roll稳定，允许适量pitch；用独立项/容许区间表达，不把姿态全关掉 |
| `lin_vel_z_l2` | −5，机身系z速度 | 保留 | 若实际代价压过推进收益，可试降至−1；身体系z不等于世界系爬升速度，先看真实贡献 |
| `joint_mirror` | −1，对角thigh/shank同角 | 保留 | 前后腿登不同高度时需放松同步；可从−.2或0作独立消融 |
| `feet_air_time_variance` | −5，时长方差 | 保留 | 若限制跨阶时序，可减弱；它不直接等价于对角相位约束 |
| `base_height_l2` | −16，目标.30 m，base附近射线地面参考 | 保留 | 继续限制合理支撑高度，核对台阶边缘参考跳变；不是固定世界高度.30 m |
| 足滑/动作差/扭矩/功率等 | 通用约束 | 保留 | 首轮保留，避免把登阶学成拖脚或持续饱和 |
| `illegal_contact` | 当前None | 新任务显式定义 | 合理base接触/失稳应失败重置；正常足端触阶不等于失败 |

平地与楼梯区域可以用训练期地形元数据选择代价，这是奖励分条件计算，不是部署必须手动切换策略。roll/pitch分开若用重力投影作近似，要注意小姿态下y分量主要对应roll、x分量主要对应pitch，不能写反。

第一组最小比较：同样混合任务和checkpoint，用原行走奖励作A；B只解除楼梯区域固定足高约束并放宽必要pitch；若B仍在首阶前停滞，再单独加推进/成功事件。若主要是踢阶，才试净空项；若主要是支撑转换失败，再检查同步项。这样能回答哪种修改起作用，而不是把所有奖励改变混在一起。

## 参考工程及建议阅读顺序

以下均在2026-11-30实际访问作者/官方源码。跨机器人、仿真版本和观测输入不同，数值不可直接移植；网络仓库main/master会变化，正式复现需记录实际commit。

1. **Isaac Lab官方Go2 rough（最贴近当前工程）。** 看[Go2配置](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py)与[公共环境RewardsCfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)。该版本以跟速、air time、动作平滑、扭矩等构成rough奖励，Go2覆盖xy=1.5/yaw=.75、air time=.01，且base_contact终止有效；无需将“登阶”等同于大量专用奖励。其policy含线速度和height_scan，与本项目45维盲走不同，因此是任务/奖励结构参考，不是直接适用的部署配方。
2. **leggedrobotics/legged_gym（理解地形课程与基础奖励）。** 看[奖励实现](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)，重点`_reward_tracking_lin_vel`、`_reward_tracking_ang_vel`、`_reward_feet_air_time`、`_reward_stumble`；再看[terrain.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/utils/terrain.py)。它生成不同难度台阶并使用通用运动奖励。`stumble`惩罚足端撞竖直面的信号可参考，但盲走可能用轻触探测，不能无差别加很强的碰撞惩罚。
3. **Robot Parkour Learning（后续选读，条件奖励/课程的范例）。** [作者工程](https://github.com/ZiwenZhuang/parkour)，重点[legged_robot_field.py](https://github.com/ZiwenZhuang/parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot_field.py)中的`_reward_penetrate_depth`、`_reward_penetrate_volume`、`_reward_tilt_cond`及按障碍改变终止阈值的代码。参考它如何让约束随障碍变化，不把障碍区域和非障碍区域都锁成同一种姿态。作者[论文](https://arxiv.org/abs/2309.05665)包含视觉策略与蒸馏；不是本项目无相机PPO的即插即用方案，首轮不照搬整套训练或权重。

## 实施范围、验证与后续

首轮建议保留原PPO算法、模型和输入/动作契约，使用完整checkpoint新建warm-start run，不覆盖已能走的策略。实际起点从现有完整训练run同条件回放选择，不把某一轮编号当成万能起点。既有`train.py`可恢复权重并重建optimizer；跨experiment目录加载的边界见既有实施清单。

本轮静态确认`stairs_env_cfg.py`、`stairs_terrain.py`、`mdp/stairs_terms.py`均尚不存在；本文伪代码也没有注册成可用奖励。下一步实现这些模块后，先验证几何、reset、指令死区、成功/失败事件与dt计数，再跑小环境短训。长训前必须验证实际动作范围内18 cm可达性。实际评测需分阶高、初始距离/角度和随机种子统计登顶率，包含平地对照和平台过渡，不用平均reward或一次成功代替验收。

本轮实际使用系统`/usr/bin/python3`（3.10.12）做现有源码AST核对、上述跟踪奖励与dt示例计算；`git diff --check`和新增文档本地链接检查通过。没有运行新地形、新奖励、Isaac短训、长训、sim2sim或实机。
