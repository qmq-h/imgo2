# PPO 连续上楼项目：已实现结构与运行入口

> 此页保留 2026-11-30 的直梯实现和服务器命令。当前本机代码已合并，运行请使用[金字塔楼梯的唯一任务入口](ppo_stair_course_2026-12-01.md#当前的凸凹金字塔楼梯任务)。

核对日期：2026-11-30。用户授权按讨论建立项目。已新增独立`velocity/stairs/`任务包，沿用现有PPO训练/导出、模型、45维Actor及动作接口。原PPO/AMP/HIM环境和部署配置未修改；共享`ppo/train.py`仅增加显式本地checkpoint路径支持，便于跨实验warm-start。

2026-11-30 服务器移植与实际场景验证见[本页末尾](#服务器移植与验证)。服务器复用自己的旧训练入口和 Rough 配方，两个楼梯场景已在 GPU 上通过短步进。

**已修复／已完成：** 场景、专用MDP、课程、任务注册与有界预览源码已落地；23项新增离线测试、100格/640盒几何检查、语法与资源路径检查通过。上述受测数值/接口已验证。

**已修，待运行验证：** Isaac任务实际构造、完整观测维数/顺序、PhysX接触/reset时序、GPU小环境短训及正式导出。**能力待验证：** 18 cm机械/动作/力矩可达性、多阶登顶率、平地保留、平台过渡、跨引擎与实机。当前没有训练出新策略，不把代码落地标成“18 cm上楼已完成”。

本机没有可用CUDA/NVIDIA设备。实际尝试有界`--config-only --headless --device cpu`启动，Kit报告GPU/PhysX上下文创建失败，并有安装目录缓存/配置不可写错误；未到达`CONFIG_CHECK_PASSED`标志。虽然进程退出码为0，本轮按**启动未通过**记录。[原始输出](ppo_stairs_isaac_startup_2026-11-30.txt)。无长训练、硬件运行、提交或推送；`git pull --ff-only`因`.git/FETCH_HEAD`只读失败，保留原有用户修改。

## 文件与任务

目录相对仓库根：

```text
imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs/
├── __init__.py
├── stairs_env_cfg.py
├── terrain.py
├── geometry.py                 # 标准库几何：网格/状态共用同一位置定义
├── mdp/
│   ├── __init__.py
│   ├── state.py                # 逐环境状态、一次成功事件、每控制步缓存
│   ├── events.py
│   ├── commands.py
│   ├── rewards.py
│   ├── curriculums.py
│   └── terminations.py
└── agents/
    ├── __init__.py
    └── rsl_rl_ppo_cfg.py
```

| 任务ID | 默认行为 |
|---|---|
| `Imgo2-stairs-ppo` | 4096环境、40 s回合，40%平地列/60%楼梯列，初始等级0，成功升阶/失败降阶 |
| `Imgo2-stairs-ppo-preview` | 10环境、固定两阶8 cm；关闭课程、观测噪声和已配置的质量/COM/摩擦/增益随机化 |
| `Imgo2-stairs-ppo-play` | 单环境、固定12阶18 cm，名义模型/无课程；保持同样Actor接口 |

普通多环境按标准TerrainImporter分配列，比例近似随环境数离散；单环境额外固定到楼梯列，避免只有一个环境时总落在首个平地列。任务包注册代码已实际执行并验证Gym注册信息，但尚未通过真实Isaac启动后的全包发现和配置构造。

## 地形、课程与调整位置

实际默认值以源码为准：

- `geometry.py:DEFAULT_STEP_COUNTS`：`2,4,6,8,10,12,12,12,12,12`。
- `geometry.py:DEFAULT_STEP_HEIGHTS`：`4,4,4,4,4,4,8,12,15,18 cm`。先练低阶高度下的连续阶数，再提高阶高，末级精确18 cm。
- `terrain.py:StairTerrainGeneratorCfg`：每格10×4 m，楼梯宽2.4 m，第一立面距格起点2 m；出生点在下方x=1 m。踏面按楼梯列轮换30/35/40 cm，顶部平台至少2 m。
- 地形生成器与MDP都通过`geometry.py`获得阶数/阶高/立面/出生点，禁止分别复制一套预期几何。100格合并为静态网格，最终累计爬升2.16 m。[离线几何示意](ppo_stairs_layout_2026-11-30.svg)不是PhysX画面。
- 修改课程长度后，`num_rows`必须等于两张等级表长度；格长必须覆盖接近平地+最多阶数×最大踏面+平台。`check_stairs_project.py`读取生产配置AST而非复制参数，会在不一致时失败。
- 楼梯root重置为模型默认出生高度加下方origin，xy小扰动、yaw±.12 rad；平地保留较广yaw。楼梯vx=.25–.40 m/s、vy=0，并由指令源根据世界+X路线修正yaw；平地保持普通速度/转向/10%站停采样。楼梯专用命令不继承旧`.2 m/s`死区。
- 每个回合完整登顶且最终未因真实失败终止才升一级，未完成或摔倒降一级；已到最高级时保持，不随机回低级。平地不按登阶指标升降。初始reset不会被当成失败样本。

`stairs_enable_curriculum=False`只关闭升降级，固定测试几何由preview/play类或预览脚本的`--level`确定。训练课程是首版候选，未证明最优。

## 奖励、成功与失败

原跟速、足滑、动作差、扭矩/加速度/功率等项复用PPO；新任务内替换的函数不改公共奖励：

- 平地保留原摆动足机身高度约束；楼梯关闭该固定足高代价。未加入额外地形净空奖励，后续确认踢阶后再消融。
- 平地水平姿态仍按原代价；楼梯保留roll稳定，对pitch允许约.25 rad容许区间后再惩罚。
- 楼梯机身z速度、对角关节同角、足端时长方差的代价乘.2；平地保持原系数。这些都是首版参数，需与原配方对照。
- 楼梯机身高度参考接触足所处支撑面平均高度，无接触时回退到base下方解析地面；平地继续用公共射线高度项。脚端与接触传感器按名称对齐索引。
- `stair_progress`权重.35，只奖励超过本回合历史最远位置的新距离，后退有小代价；不靠前后移动反复刷分。路径外或不直立不给正向奖励。
- `stair_success`为实际一次+5：事件函数除以`step_dt`，再由RewardManager正常乘dt；真实失败同拍不支付成功奖励。

成功需要四足全部越过末阶并在顶部安全区，足端高度符合上平台、至少两足承重、机身正常支撑且直立，持续.3 s；并非要求四足同时触地。成功事件每回合一次，成功后仍保留平台行走。Actor中没有加入地形高度/类型/终点输入；训练指令源沿已知路线纠偏不代表策略具备自主导航或自动登顶刹停。

base接触、严重倾倒/高度过低、楼梯路线侧向或后向越界会失败；平地格边界、成功后走完平台为时间截断，与失败分开。中途高抬脚/跳起、只有前腿上平台和超时不算成功。`Curriculum/terrain_levels/`下记录`level`、`success_rate`和本次参与统计的楼梯回合数；统计是触发reset的楼梯样本，不含平地，需独立评测给出分高度/阶数成功率。

## 本机／服务器运行

以下从仓库根执行。先激活匹配的Isaac Lab环境，并将`IMGO2_ISAACLAB_PYTHON`指向该环境解释器。本机已确认存在的示例为`/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python`；服务器必须替换，不能照搬个人路径。默认启动器的`/opt/conda/envs/isaaclab/bin/python`在不同机器上也须确认。

### 1. 无GPU也能做的前置检查

```bash
python3 imgo2_rl/scripts/tools/check_stairs_project.py
python3 imgo2_rl/tests/test_stairs_geometry.py
python3 imgo2_rl/scripts/tools/check_asset_paths.py
# 使用已安装torch/numpy/trimesh/gymnasium的解释器：
"$IMGO2_ISAACLAB_PYTHON" -m unittest discover -s imgo2_rl/tests -p 'test_stairs*.py' -v
```

### 2. 在有可用Isaac GPU的机器上先看场景

```bash
# 无headless会显示GUI；零动作，只用于场景/出生/接触检查，250控制步后退出
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/preview_stairs.py \
  --num_envs=10 --steps=250

# 看最终12阶18 cm；一个环境也会选中楼梯
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/preview_stairs.py \
  --level=9 --num_envs=1 --steps=250

# 仅构造配置：必须看到CONFIG_CHECK_PASSED，不能仅凭退出0判定成功
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/preview_stairs.py \
  --headless --config-only
```

如需观察现有行走策略，可以额外传`--policy=/实际存在的正式导出/policy.pt`；该参数是45维输入TorchScript，不能传训练checkpoint。脚本只加载已有导出件、不导出新策略。零动作在低阶前站立不证明训练策略可通行。更长的有界回放可用`--steps=2200`覆盖一个40 s回合的reset时序。

### 3. 场景通过后才做小环境短训

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/train.py \
  --task=Imgo2-stairs-ppo --headless --num_envs=64 --max_iterations=2 \
  --run_name=stairs_smoke
```

这只测试采样/更新链路。需另外验证完整回合reset、成功/失败、课程和动作可达性后才安排长训练，不能把2轮短训当作步态验收。

从完整行走checkpoint初始化，仍新建独立楼梯运行：

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/train.py \
  --task=Imgo2-stairs-ppo --headless --num_envs=64 --max_iterations=2 \
  --resume --warm_start --checkpoint=/实际存在的原行走run/model_N.pt \
  --run_name=stairs_warm_smoke
```

示例中的checkpoint是占位路径，必须替换。`train.py`现在支持本地文件的绝对路径/相对路径；原regex选择器保持旧查找。`--warm_start`保留原权重和迭代号，重建优化器，保存源checkpoint哈希，不修改原运行；最大迭代数按追加轮数处理。输入维数/顺序仍须与源checkpoint核对。

日志目录为`logs/rsl_rl/base_move_stairs/<run>/`，相对启动时工作目录。正式导出仍走现有PPO `play.py`与`Imgo2-stairs-ppo-play`，不手工拼TorchScript：

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/play.py \
  --task=Imgo2-stairs-ppo-play --headless --num_envs=1 \
  --checkpoint=/实际存在的楼梯run/model_N.pt --export_only
```

这些Isaac命令本轮均未跑通，不应立即启动默认5000轮长训。

## 实际验证与限制

- 系统`/usr/bin/python3`3.10.12：几何/源配置标准库检查、AST/编译、8项标准库测试通过。
- env_isaaclab Python3.11.15、torch2.7.0+cu128（CUDA不可用）、trimesh4.5.1：15项CPU张量/实际网格生成/指令与注册测试通过；与前述合计23项。mock场景不替代PhysX。Gym注册在隔离调用包入口时验证，不等于真实Isaac全包导入已成功。
- [静态结果与源码哈希](ppo_stairs_project_check_2026-11-30.json)：从生产配置读取100格、640盒、4列平地/6列楼梯和精确2.16 m最高平台。预览SVG由同一配置生成。
- `check_asset_paths.py`与`check_ppo_rough_config.py`通过，原机器人资源和rough奖励选择器保持有效；无模型修改，因此未为此重跑模型生成或训练。
- `git diff --check`、本文本地链接检查通过。没有完成真实环境构造、GPU短训、步态、sim2sim或硬件验收。

本轮没有新增生产修复以外的模型/数据来源或部署接口。下一步所缺环境为可用NVIDIA GPU/驱动、可写的Isaac缓存/配置目录及匹配依赖；其上需要依次通过配置、场景、完整回合与短训，才能更新PPO-STAIR18-01运行状态。

## 服务器移植与验证

2026-11-30 按用户要求，将当前楼梯任务移植到训练服务器的 `/root/Desktop/imgo2`。只新增 `velocity/stairs/` 下的 13 个 Python 文件、`imgo2_rl/scripts/rl_lab/ppo/preview_stairs.py` 和 `imgo2_rl/scripts/tools/check_stairs_project.py`。15 个文件通过逐字节核对。上传前后核对的 198 个服务器现有文件 SHA-256 一致，覆盖原 Python 源码、根维护文档及启动器。移植包 SHA-256 为 `2cd073ab9464355d452c8f60ae9a0a483b00a4b9a3987370b3eacf70a2cff140`，各楼梯任务模块指纹见[项目离线结果](ppo_stairs_project_check_2026-11-30.json)。服务器原有 Git 元数据出现 `fatal: bad object HEAD`，本次按文件范围同步。

服务器楼梯环境继承服务器现有 Rough PPO 配置。实际在 Isaac Lab 载入环境配置时读到：

| 奖励项 | 服务器楼梯权重 |
|---|---:|
| 线速度跟踪 | 1.5 |
| 转向跟踪 | 1.2 |
| 机身高度 | −35.0 |
| 楼梯推进 | 0.35 |
| 楼梯登顶 | 5.0 |

**已完成验证**。服务器解释器为 `/opt/conda/envs/isaaclab/bin/python`（Python 3.11.15、Isaac Lab 2.3.2.post1、Isaac Sim 5.1、RSL-RL 3.0.1、RTX 4090）。标准库检查通过 100 格、640 个盒体。本机原楼梯测试重跑 23 项全部通过。服务器真实 GPU 场景运行结果如下。

| 任务 | 环境数 | 完成控制步 | Actor 观测形状 |
|---|---:|---:|---|
| `Imgo2-stairs-ppo-preview` | 2 | 16 | `(2, 45)` |
| `Imgo2-stairs-ppo` | 4 | 32 | `(4, 45)` |

两次都检查了观测与奖励的有限性。第一次预览正常退出时标准输出未完整刷新，用无缓冲诊断复跑确认完成标记。服务器场景可用以下命令复核。

```bash
cd /root/Desktop/imgo2
PYTHONUNBUFFERED=1 bash imgo2_rl/scripts/run_isaaclab.sh \
  imgo2_rl/scripts/rl_lab/ppo/preview_stairs.py \
  --task=Imgo2-stairs-ppo --headless --device=cuda:0 --num_envs=4 --steps=32
```

**待验证**。PPO 更新、完整回合、登顶成功后的课程晋级、18 cm 通行率仍需实跑。本次仅启动有限步数的零动作场景。服务器的旧 `train.py` 以 `get_checkpoint_path` 在实验日志目录内查找续训权重。上文带 `--warm_start` 和跨实验绝对路径的命令适用于本机新版入口，服务器首次短训用不带续训参数的命令。若需要由服务器现有 Rough checkpoint 初始化，须另验证楼梯运行专用的加载方式。
