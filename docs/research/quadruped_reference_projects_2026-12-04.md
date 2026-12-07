# 四足训练、回放与部署参考工程筛选

核对日期：2026-12-04。用户希望有能参考、训练和部署的完整四足开源工程。本文核对项目作者 README、版本矩阵、任务注册及部署目录，不安装依赖、不启动外部训练、不迁移本项目配置，不将作者演示等同于本机复现。

> 范围纠正：用户随后明确要的是 **SuperMimic 四足参考工程**，现有 Imgo2 已能用 PPO 正常训练部署。本文原先将通用 PPO 工程列为主建议属于需求误判；下文仅保留为通用参考资料，不是当前接入建议。当前候选与选择依据统一见[SuperMimic 四足参考](supermimic_quadruped_data_review_2026-12-04.md#当前需求四足-supermimic-工程不重建-ppo-闭环)。

## 选择结论

没有所有机器人共用且免适配的“唯一标准整包”。以下比较的是通用任务环境 + PPO/RSL-RL + 策略导出 + 仿真/硬件控制器，保留用于已有部署链的查阅；用户当前不需要新建 PPO 闭环，当前方向已确定为 SuperMimic。

| 工程 | 已核对的范围 | 适用与限制 |
|---|---|---|
| [robot_lab v2.3.2](https://github.com/fan-ziqi/robot_lab/tree/v2.3.2) + [rl_sar](https://github.com/fan-ziqi/rl_sar) | 多构型 flat/rough 速度任务，RSL-RL 训练/回放；作者将 Gazebo/真机部署指向 rl_sar，后者列出 Go2 的 Gazebo/MuJoCo/实机支持并提供自定义机器人入口 | 适合学习通用训练到部署链并移植 Imgo2。框架支持 rough 不等于已验收本机 18 cm 楼梯；硬件后端仍需接本机接口 |
| [wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab/tree/6c95d9feef4814c25eb6536e61bb38e1d1d718d4) | `go2-flat`/`go2-mixed` PPO，另有 MoE-CTS；混合楼梯/坡地/障碍；play 导出 TorchScript/ONNX/配置，内置 MuJoCo 场景，配套[Go2 C++部署](https://github.com/wty-yy/unitree_cpp_deploy/tree/go2)，公开权重/配置和 RoboGauge | 最贴近楼梯/越障研究目标。先普通 PPO，再比较复杂算法；Go2 参数与权重不直接适配 Imgo2，预算和任务分布也需独立评估 |
| [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) | 宇树官方 mjlab/MuJoCo Warp 训练；源码注册 `Unitree-GO2-Flat` 和 `Unitree-GO2-Rough`，有 `deploy/robots/go2` C++ 入口及 ONNX 导出说明 | 适合独立尝试 MuJoCo 训练部署链；官方后端是 Unitree SDK2，不能当成 Imgo2 电机通信层。没有在本机验证依赖安装或训练性能 |
| [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3) | 官方 Isaac Lab 训练框架，Go2 任务和 `deploy/robots/go2` 存在，含 MuJoCo sim2sim/实机部署流程 | 与现有 Isaac Lab 2.3.x 接近的另一官方参考；仍需迁移机器人和观测/控制契约，不优先并行维护多套框架 |

## 版本与证据

- `robot_lab`：本轮默认分支提交 `26acb225aad129e222da7a34ba11f39e29b73e39`，README 已面向 Isaac Lab 3.0/Python 3.12。另实读 `v2.3.2` 标签的 README，标注 Isaac Lab 2.3.2、Python 3.11，并列 Isaac Sim 4.5/5.0/5.1 兼容。已有 2.3.x 环境优先匹配旧标签，不将 main 命令混入旧环境。[固定标签说明](https://github.com/fan-ziqi/robot_lab/blob/v2.3.2/README.md)
- `rl_sar`：提交 `376d42c9b128f963ab08579762d5a216a976ce39`，README 的支持矩阵和新增机器人清单可作入口；Python 版标记暂停维护，若用当前主线优先看 C++ 路线。不同平台/机器人支持范围按矩阵区分。
- `go2_rl_lab`：默认分支 `lab3.0`，提交 `6c95d9feef4814c25eb6536e61bb38e1d1d718d4`，文档要求 Isaac Lab 3.0/Sim 6.2/Python 3.12，使用仓库自带 RSL-RL。训练入口默认为 Newton MJWarp；也提供 PhysX 选项。不是将本项目外部 RSL-RL 随意升级即可接入。算法和预算更详细的本地核对沿用[12/02复审](../training/go2_rl_lab_moe_cts_review_2026-12-02.md)。
- `unitree_rl_mjlab`：提交 `f954f6e28d214153a340e43e475853cbcc16df88`，README/setup 标注 mjlab 1.6.0、MuJoCo/Warp 3.11.0、RSL-RL 5.4.2，建议 Python 3.11。源码任务注册和 Go2 部署目录已核对；不把“有目录”当本机 Go2/Imgo2 已验收。
- `unitree_rl_lab`：提交 `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3`，README 标注 Isaac Lab 2.3.0/Sim 5.1.0。存在 Go2 部署 CMake、状态类和配置；README主要命令以 G1 为例，不能原样复制成 Go2 命令。

本次均通过 GitHub 连接器读取，不在工作区新建外部仓库。上述依赖是作者声明，不是本机安装测试结果。固定版本和提交优先于动态分支说明。

## 建议怎样用参考工程

1. 首先保留参考项目原机器人模型和原配方，回放公开权重（若提供），核对 train→play/export→MuJoCo 链，再决定是否安排有界短训/正式训练。此处是后续建议，未启动任何作业。
2. 第一轮先使用普通速度 PPO，确认数据流、地形课程、观测和动作含义，再增加 MoE、教师学生或世界模型；这不是断言所有 rough 任务都必须先平地预训练。公开从零课程案例见[既有流程核对](quadruped_training_workflows_2026-11-03.md)。
3. 移植 Imgo2 时修改唯一模型源的引用、机器人资产/任务、关节名称顺序/符号/默认角、PD/力矩与速度限制、动作缩放、控制周期、观测排列/历史/归一化、足端/碰撞和奖励尺度。不能把 Go2 checkpoint 当 Imgo2 已训练策略，也不能只换 URDF 就直接部署。
4. 参考硬件控制器时，将通信/状态读取/目标下发接到本机现有接口。正式训练策略仍经本项目对应算法的 `play.py` 导出；改变算法/输入接口必须先确定新导出契约，不手写替代导出或拼接 TorchScript。
5. 在独立环境尝试外部工程，保留本机现有训练依赖和未提交修改；不为浏览参考代码升级现有 Isaac Lab。模型保持 `imgo2_description/` 唯一源，部署适配和短训结果分别记录。

## 世界模型工程的定位

如果本次“玩玩”专指 SuperMimic/世界模型，候选仍是 [Houserz/supermimic-quadruped](https://github.com/Houserz/supermimic-quadruped)（参考动作跟踪）与 [Appleatcore/supermimic_go2](https://github.com/Appleatcore/supermimic_go2)（任务奖励扩展）。它们的构型适配、数据和仿真/实机边界统一见[既有筛选](supermimic_quadruped_data_review_2026-12-04.md)，不与通用训练部署基线的成熟程度等同。未收到用户选定前，本文只提出默认优先顺序，不开始搭建任一框架。

## 已修复／待修复与验证限制

- 已修复（文档）：补齐通用训练/部署、楼梯配方和 MuJoCo 官方框架的选型入口、版本差异及自定义机器人适配边界；无生产代码修复。
- 已核对：作者 README、版本标签、两个官方仓库的 Go2 任务/部署目录、Go2 RL Lab 配套 C++说明；新增本地链接和文档 diff 检查。
- 待确认（沿用 RESEARCH-LEARN-01）：方向已明确为 SuperMimic；仍需实际 GPU/环境、候选固定版本、预训练回放与短训/导出/部署验收。当前只完成静态筛选，不宣称外部工程已在本机跑通。
- 本机已有大量未提交改动，保留不动；此前 `git pull --ff-only` 因 `.git/FETCH_HEAD` 只读失败，未同步远端或提交。此轮只维护本文和 README。
