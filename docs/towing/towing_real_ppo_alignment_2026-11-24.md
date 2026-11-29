# 真机模型与新版 PPO 的 towing 对齐


## 2026-11-25 下载权重确认

用户确认 Downloads 中 22:52 下载的 `policy.pt` 为最新策略。其 SHA256 与 ROS2/towing 当前 PPO 槽位逐字节一致，为 `329e993a955a2d8235ab1841b20347523ddd4d6fe1b12a50c8d61a0d7a2c4173`。TorchScript ZIP 完整性与归档中的 45→512→256→128→12 张量尺寸已静态核对，因此槽位已是该文件版本。原始 checkpoint 对账和运行时加载仍待验证。

## 2026-11-25 以 xiaoji 分支为配置基准

以 GitHub `xiaoji/imgo2_real@a03f02b` 各入口实际生效的参数为准。源码和配置比对确认当前分支已对齐：

| 入口 | PPO Kp/Kd | 固定姿态 Kp/Kd |
| --- | --- | --- |
| Isaac Lab PPO / towing 共享训练资产 | 25/0.5（标称，towing reset 按原配置随机化） | — |
| ROS2 仿真 | 25/0.5 | 60/2 |
| 独立真机 | 25/0.8 | 60/2 |

机器人 Xacro、两份 real URDF 和 MuJoCo XML 的有效内容与来源一致。base 质量为 5.53394020 kg，惯量对角为 0.03866860／0.10411461／0.12554111 kg·m²，非对角项与各连杆惯量也一致。新 towing 沿用此生效惯量和该入口的增益，训练示例使用基准 URDF 及默认摩擦；X45 候选只留作独立对照。

Python 3.11.9 下，逐项比对 XML 和两端各 12 轴增益通过，资产路径和 Gazebo/MuJoCo 静态对照通过，冻结策略测试 18 通过、4 项缺 PyTorch 跳过。未启动训练、仿真或真机，仍待原始 run 对账及带载验证。

## 2026-11-25 补同步

GitHub 的 `xiaoji/imgo2_real` 于 11 月 24 日 22:34（北京时间）更新到 `a03f02b`，晚于 21:23 的首次对齐提交 `c7ddd15`。本轮已把 towing 指向的 ROS2 PPO 换成该提交的版本，SHA256 为 `329e993a955a2d8235ab1841b20347523ddd4d6fe1b12a50c8d61a0d7a2c4173`。ZIP 校验通过，8 个张量存储条目与 `81fa54a` 全部不同。源分支同提交的评测文档记载 `2026-11-23_01-35-37/model_8000.pt` 和导出件在 1024 组输入上的输出最大差为零；文档缺少与此次入库文件直接对应的哈希，本机也无原 checkpoint，仍需按同输入对账。两引擎评测的 25/0.8 是采集时的 PD。

同提交新增 `IMGO2_NATIVE_JOINT_FRICTION=1`，通过共享资产在 Isaac Sim 5+ 使用四腿 PhysX 原生摩擦。按髋／大腿／小腿排列，静摩擦为 0.14875／0.180／0.325 N·m，动摩擦为 0.14875／0.180／0.195 N·m，黏性摩擦为 0.10／0／0.20 N·m·s/rad。PPO 与 towing 都可显式开启此开关，默认继续使用 DCMotor、25/0.5 和零关节摩擦。发布权重是否在启用摩擦后训练，需源 run 的 `params/env.yaml` 或启动记录确认。Rough 配置在这两个提交间逐字节相同。两份 real URDF 只改变注释和换行，有效惯量与几何相同。启动器同步补齐共享工具和项目模块路径。

本轮使用 Windows Python 3.11.9，资产路径、语法编译、Bash 语法、towing dry-run、有效 URDF XML 对照通过。冻结策略专项 18 通过、4 项缺 PyTorch 跳过；Linux 启动器回归 5 项在 Windows 跳过。未启动训练、仿真或实机。

以下首次同步记录保留当时的权重和验证状态；训练示例中的路径现已指向 `a03f02b`。

## 分支与移植范围

2026-11-24 在 GitHub 查到来源分支为 `xiaoji/imgo2_real`，分支头是 `81fa54a`。本地 `main` 的 v6 文档提交已重放到远端 `795333c` 之上，得到 `6f1534b`。随后以该版本 rebase `imgo2_real` 并保留合并历史。旧分支头 `37e475b` 留在 `codex/imgo2-real-pre-rebase-2026-11-24`，开工前的未提交修改已恢复，原 stash 仍保留。历史 README 冲突以 main 的维护记录为基础，原分支叙述可从备份分支查阅。

- 移植 `81fa54a` 中 ROS2 仿真 PPO 的 TorchScript 文件，SHA256 为 `84a46cd0949f4a23dbd20a4027c45fd82f0f46a493d8e83c4f91d92b90f7088d`。真机入口 `imgo2_deploy/real/policy/ppo/` 仍使用原策略。来源提交给出了导出件，未能确认对应的训练 run、源 checkpoint 或运行时 Hydra 覆盖。仓库中的 Rough 配方和 5300 续训脚本分别有各自的用途，不能据此给这份权重认定训练谱系。
- 同步真机 Xacro、两份 real URDF 和 MuJoCo MJCF。四髋和四大腿关节原点调整，髋和右侧足端碰撞位置及两个后髋的视觉偏移随来源同步。关节轴、限位和惯量与移植前 real URDF 相同。Isaac Lab 的 PPO 和 towing 统一经 `IMGO2_CFG` 读 `imgo2_real.urdf`。该文件 SHA256 为 `0d19ce0efcf37c65b17f984f53c10a74a473d4319f445a77b4999da3ce28aabf`。Gazebo 继续使用来源中 IMU 为 200 Hz 的生成物，Xacro 的 100 Hz 差异仍在。
- 迁入 Rough PPO 奖励、命令和课程配置及依赖，连同 PPO 训练和导出入口。默认执行器使用 DCMotor、Kp 25、Kd 0.5。源分支的左前腿附加阻力模型只在显式构造实验资产时启用。towing 继续用 main 的增益随机化、5 ms 物理周期和 50 Hz 上下层控制，动作契约仍为 v6 的 12 维关节残差。任务前进速度仍是 0.5–1.0 m/s。新版权重在这个范围的覆盖需实测，通用 PPO 契约中的历史速度包络不能作为依据。
- rebase 后冻结策略仍指向 main 的旧部署路径，重定位到了现有的 `imgo2_deploy/ros2_ws/policy/imgo2/`。训练、回放测试台及质量突变扫描能取到同一路径。仅在显式选 PPO 时使用新版权重，现有 AMP 默认入口保留。

## Sim2real 对照操作

2026-11-25 复核 GitHub 分支头仍是 `a03f02b`。当前 ROS2 仿真和 towing 选用的 PPO 与该提交逐字节一致（Git blob `450abca55b5c7cae4001f11e9da244408c546685`）。独立真机策略也与源分支各自的真机文件一致（blob `f61351e`）。

- **执行器对照。** 从下方的同一训练命令开始，基线使用默认 DCMotor。摩擦组只在命令前加 `IMGO2_NATIVE_JOINT_FRICTION=1`，另取 run 名，例如 `real_geometry_xiaoji_ppo_friction`。训练和回放用同一摩擦开关。源分支的 25/0.8、额外反馈延迟 0 ms 是 PPO 跨引擎采集条件。对照时记录实际 PD 和反馈延迟；当前 towing 的名义 25/0.5 和 reset 增益随机化仍按训练配置。
- **机身惯量对照。** 移植了源分支的 [惯量工具](../../imgo2_rl/scripts/tools/scale_base_inertia.py)。源分支在 URDF 注释里的候选惯量可由下方 X 向收缩命令复现。候选只用于通过 `IMGO2_URDF_PATH` 显式选择的 Isaac Lab 对照。每组使用同一 PPO、地形、速度和工况，惯量组沿用与各自基线相同的摩擦和增益。

```bash
python imgo2_rl/scripts/tools/scale_base_inertia.py \
  --input imgo2_description/urdf/imgo2_real.urdf --axis x --shrink-percent 45 \
  --output logs/sim2real/imgo2_base_x45.urdf
IMGO2_URDF_PATH=logs/sim2real/imgo2_base_x45.urdf \
  python imgo2_rl/scripts/tools/check_asset_paths.py
```

候选沿 X 轴保留尺度，垂直于 X 的两个坐标尺度缩至 55%。Windows Python 3.11.9 临时目录验证通过，`Ixx` 为 0.0116972515 kg·m²，质量、质心、关节与碰撞几何一致，网格可解析，已有候选不会被覆盖。已检查 PPO towing dry-run 和冻结策略契约（18 通过、4 项缺 PyTorch 跳过）。训练、候选惯量的带载响应和真机复测仍待确认。

## 上层策略与部署

`imgo2_deploy/ros2_ws/policy/imgo2/towing/model_1300.pt` 是旧 v5 上层训练 checkpoint，仅作归档。原策略目录 README 归入本记录。此前工作区的 towing v6 FSM、YAML 和 decoder CSV 改动已按原状态恢复，本地部署记录保存在 `docs/deployment/towing_v6_model2000_port_plan_2026-11-16.md`。新的训练应新建 run。导出 v6 上层产物继续用 towing 的 `play.py --export --checkpoint <新 run 的 checkpoint>`，产物是 57 维帧到 12 维残差，当前 PPO 是下层 45 到 12 的独立产物。

从仓库根执行，以下是留待训练机运行的新 run 入口。本轮没有执行训练命令。

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/towing/train.py \
  --task Imgo2-towing-upper-rl-lab --headless --policy ppo \
  --policy-checkpoint imgo2_deploy/ros2_ws/policy/imgo2/ppo/policy.pt \
  --run_name real_geometry_xiaoji_ppo
```

完整上层回放用 towing 的 `play.py`，给同一 checkpoint 同时传 Hydra 覆盖 `env.actions.high_level_velocity.policy_name=ppo` 和 `env.actions.high_level_velocity.policy_checkpoint=<新版 PPO 绝对路径>`，使回放底层与训练一致。测试台则用 `--policy ppo --policy-checkpoint <新版 PPO 路径>`。

## 验证与待确认

- Windows Python 3.11.9：资产引用通过（17 个网格引用无缺失）、XML 对照核对 8 处关节原点变化、MuJoCo/Gazebo 静态对照通过（12 活动关节、17 连接、33 碰撞几何）、Python 编译及 Bash 语法检查通过。冻结策略专项测试 22 项中 18 通过、4 项因缺 PyTorch 跳过。测试台 PPO dry-run 通过。TorchScript 压缩包完整，工作区权重与来源提交的 Git blob 一致。
- towing 全部 unittest 共 639 项，554 通过、81 跳过，4 项因本机缺 NumPy/PyTorch 报错。全仓模型门禁仍报告历史网格指纹和 4 份 real/real_wrong URDF 未登记。部署布局检查仅剩 Windows checkout 的 `core.symlinks=false` 使 ROS 模型链接落成普通文件，Git 索引依然保存为软链。
- 未运行 PPO、towing 训练、Gazebo、MuJoCo 动态仿真或真机。需从训练端拿到对应 run 的 `params/env.yaml` 和原 checkpoint，核对确定性输出与部署 LibTorch 加载，再做同载荷的 Isaac Lab 短测。实机俯仰模式生成运动学表也需独立核对。
