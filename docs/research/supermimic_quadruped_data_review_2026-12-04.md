# Imgo2 接入 SuperMimic：数据来源与验证边界

核对日期：2026-12-04。范围：本机现有数据、采集脚本与模型静态核对，外部官方/社区工程资料核对。未安装外部工程、下载动捕、转换数据、启动训练或硬件。以下路线是建议，不是已完成结果。

## 结论与两类数据

用户进一步明确目标为上楼梯和越障，优先考虑用任务奖励直接训练，无需先寻找同构型示范集。现有 Imgo2 参考动作仅作为可选的动作跟踪实验候选，不是障碍任务的开训前提。SuperMimic 的两类数据不能混用：

术语纠正：**原始 SuperMimic 动作跟踪训练需要提供参考动作数据集**；“不需要预先提供数据集”仅指其世界模型监督可由在线仿真交互生成，或另行开发无示范的任务奖励扩展，不能概括成原版完全不需要数据。原论文下游速度接口也与动作跟踪共同训练，不能拿它证明原版端到端完全无动作数据。

| 数据 | 内容与用途 | 来源 |
|---|---|---|
| 参考动作 | 身体/关节姿态和速度随时间的序列，定义跟踪目标 | 已有 MPC/策略轨迹、公开动物动捕经重定向、轨迹优化 |
| 动力学交互 | 状态、实际施加的动作、下一状态、控制周期及必要环境参数，用于训练世界模型 | 仿真器运行当前策略时在线采集；已有策略可辅助覆盖状态，但不是算法必需前提 |

“提取人走路的动作和接触信息”要区分具体处理管线：骨架姿态/速度用于构造或重定向参考目标，接触标签可能参与防滑、支撑约束、可行性筛选或奖励，不等于人的控制力矩，更不等于机器人动力学转移。用户尚未提供所指材料，不能断言其接触提取是哪一个模块。原论文附录E实际使用已重定向的 G1 BONES-SEED 库，并用足部/身体几何轨迹筛除悬空等不可行动作；不能据此推成必须先采集人的接触力才能训练世界模型。

记录中的实际关节角不是策略动作，`q[t+1]` 也不能直接代替 `action[t]`。位置控制下应明确动作是归一化网络输出、关节目标还是力矩，并保留缩放、偏置、PD、限幅、延迟与步长契约。跨 reset 的状态不能拼成连续动力学样本。奖励/终止不应被误认为必须由世界模型预测；原方法使用可微跟踪奖励和短轨迹回报。

## 本机数据核对

解释器：`/usr/bin/python3` 3.10.12，标准库 JSON/数值扫描。

| 路径（相对仓库根） | 文件 | 帧 | 间隔 | 各段首末帧跨度之和 |
|---|---:|---:|---:|---:|
| `imgo2_dataset/datasets/imgo2_motion/` | 21 | 5097 | 0.02 s | 101.52 s |
| `imgo2_dataset/datasets/imgo2_motion_new/` | 21 | 12600 | 0.02 s | 251.58 s |

两批均为每帧 61 维、数值有限。跨度按每段 `(帧数−1)×FrameDuration` 计算，不把循环重复当新增数据。新数据包含站立、前后走、侧移、原地转向与行进转弯。当前 `assets/imgo2.py` 默认选择 `imgo2_motion_new`，可由 `IMGO2_AMP_MOTION_DIR` 覆盖；这不代表外部 SuperMimic 已能读取它。

已有 `record_legged_control_amp.py` 从 ROS1 Odometry、JointState、TF 记录身体位姿、12 关节角、足端局部位置、身体速度、关节速度与足端局部差分速度。输出未保存实际控制动作，因此适合参考动作候选，不能原样当成世界模型训练数据。其默认机器路径、话题/frame、时间对齐和速度坐标系需在重采前核对。

对新数据运行已有 FK 审计：

```bash
/usr/bin/python3 imgo2_rl/scripts/tools/audit_amp_dataset.py \
  --motion-dir imgo2_dataset/datasets/imgo2_motion_new \
  --urdf imgo2_description/urdf/imgo2_real.urdf \
  --output docs/research/supermimic_motion_fk_audit_2026-12-04.json
```

21 份全部完成；FL/FR/RL/RR 恒等顺序的逐坐标 FK RMSE 各约 0.0027 m，对调 FR/RL 后约 0.223 m。逐文件哈希、帧数、模型哈希及误差见[原始结果](supermimic_motion_fk_audit_2026-12-04.json)。这只核对足端 link 原点，不是接触点、动态可行性、地面净空或外部加载器的验收；不能把结果概括为“数据已可直接训练”。

## 现成工程和数据

- [官方 HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)：算法基准，公开任务为 G1；[mjlab_research](https://github.com/HybridRobotics/mjlab_research) 为配套环境。没有据此确认任何现成 Imgo2 世界模型/策略权重。
- [Houserz/supermimic-quadruped](https://github.com/Houserz/supermimic-quadruped)：社区四足跟踪、数据下载/重定向/筛选和训练链，主要机器人是 Rover X1。核对提交 `46a81c248f4eff8eb595e63ac2d3d84d1e30e444`；Go1 例子只有重定向配置，不是完整 Go1 训练验收。其 README 的小显存配置仅有短 smoke run，不能推成同等收敛保证。作者报告的性能未在本机复现。
- [移植接口](https://github.com/Houserz/supermimic-quadruped/blob/46a81c248f4eff8eb595e63ac2d3d84d1e30e444/docs/PORTING.md)：自制 clip 为 50 Hz NPZ，含 `joint_pos/joint_vel/body_pos_w/body_quat_w/body_lin_vel_w/body_ang_vel_w/joint_names/body_names/fps`。身体在 MJCF 顺序中排列（不含 world），四元数 wxyz；本机旧格式 xyzw 必须转换。它不是“改 txt 后缀成 npz”。
- [Appleatcore/supermimic_go2](https://github.com/Appleatcore/supermimic_go2)：社区 Go2 追逐/躲避/地形任务，提交 `d9eee9b3f248e5300e636c433255db2c1c3e086a`。展示不用动作示范、用任务奖励训练的另一种用法；README 明确仅仿真，分阶段配方未全部从零端到端复现，不能认定可直接解决 Imgo2 楼梯。
- [Tencent-RoboticsX/lifelike-agility-and-play](https://github.com/Tencent-RoboticsX/lifelike-agility-and-play)：`data/raw_mocap_data` 是拉布拉多原始动捕，`data/mocap_data` 为其机器人重定向/镜像数据。可参考走、跑、跳、坐等动作；换 Imgo2 仍需重定向。README 将代码/数据限定为研究用途。
- 四足社区工程还提供 AI4Animation 犬类动捕、CyberDog2 动作列表的下载转换链：[sources.yaml](https://github.com/Houserz/supermimic-quadruped/blob/46a81c248f4eff8eb595e63ac2d3d84d1e30e444/configs/sources.yaml)。AI4Animation 标为 CC BY-NC 4.0。CyberDog2 动作列表不是完整测量状态序列；不同来源均需转换和验证。

## 当前需求：四足 SuperMimic 工程，不重建 PPO 闭环

用户已明确 Imgo2 的 PPO 训练部署可用，本次要在此基础上尝试 SuperMimic。之前将通用 PPO 工程列为首选不符合当前任务；现有 PPO 仅保留作对照和可选采样器，不再把另搭 PPO 列为前置。

| 候选 | 与当前目标的关系 | 核对范围和限制 |
|---|---|---|
| [Huangw-NKU/supermimic-go2](https://github.com/Huangw-NKU/supermimic-go2/tree/ee0ddb2ce6d1d0177cb81b8b86e010510e5013f6) | 若延续上楼/越障目标，这是最直接的任务结构参考：速度命令、平地/单台阶/楼梯/随机障碍，用任务回报而非参考动作 | 社区 SuperMimic-inspired 扩展；16步可微想象，世界模型/Critic用9点特权地形高度，Actor用本体历史和地形任务接触输入。无捆绑预训练权重、未验证真机；历史分阶段命令不含所有中断/环境数变化，不能称标准可复现整包 |
| [Houserz/supermimic-quadruped](https://github.com/Houserz/supermimic-quadruped/tree/46a81c248f4eff8eb595e63ac2d3d84d1e30e444) | 若先复现原论文“动作跟踪 + 世界模型/BPTT”，它的数据处理、训练、评估和预训练回放更完整，有机器人 spec/移植文档 | Rover X1主配置，依赖参考动作；发布的actor不足以续训，低显存例子只是短 smoke run，完整公开配方约72 GiB。不据 README/仓库目录确认四足真机部署闭环；Imgo2几何适配边界沿用本文 |
| [Appleatcore/supermimic_go2](https://github.com/Appleatcore/supermimic_go2/tree/d9eee9b3f248e5300e636c433255db2c1c3e086a) | 有现成 Go2 flat/obstacle/terrain 三份actor，适合先看四足世界模型方法训练出的效果；任务是追球/躲避，非普通速度跟踪 | 仿真限定、感知真值、分阶段训练复现限制；terrain训练用其他策略辅助采集，actor权重不足以恢复完整训练。不是现成 Imgo2 部署包 |

本轮静态读到的关键代码：Houserz `training/loop.py` 调用 `wm_trainer.update` 与 `policy_trainer.update`；`imagination/policy_trainer.py` 对 imagined return 的负值执行 backward 更新actor。Huangw `supermimic/go2/learner.py` 分别实现 `wm_update`、`policy_update`，`_model_step`先查询地形再做 `wm.predict`，策略loss由想象objective反传；确认候选不是仅把 PPO 工程改名。没有运行上述代码或独立核验其效果。

按当前障碍目标优先细读 Huangw 的速度/地形接口；如优先跑通参考动作型四足 SuperMimic，可先用 Houserz 原机器人预训练回放和有界短训。官方 [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) 用作算法语义核对，不能称为已有四足现成任务。三份社区仓库均未被本轮验证为“完整可靠的四足训练→真机部署标准工程”。

对Imgo2最终需接新策略观测/动作/导出契约，尽量复用已有硬件和控制入口；新SuperMimic正式导出路径尚未实现并验证，不能手工拼接TorchScript替代。外部运行环境需独立，尤其Huangw使用固定Isaac Lab/Newton/MuJoCo Warp和CUDA13依赖，不混入现有PPO环境。

## 官方怎样采集世界模型数据，以及成熟度判断

本轮复核官方固定提交 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` 的 [Runner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py) 与 [ReplayBuffer](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/replay_buffer.py)。`step()` 读仿真 `full_state`，当前 actor 生成动作，`_step_and_store()` 调用 `env.step(actions)` 并将当前状态、原始动作、上次动作、参考帧索引、仿真条件、终止/超时标记写入设备端按环境分开的环形缓冲区。下一时刻状态来自连续记录，采样器排除跨回合的窗口；不是另外用摄像机、rosbag 或动作录制脚本采集专家片段。训练循环反复从缓冲区取序列更新世界模型，再取起点更新策略。物理模拟器提供动力学监督，参考动作仅提供目标。无需 PPO 预训练前提；已有 PPO 辅助采样属于可选工程手段。

迁移到 Imgo2 时，可在现有 Isaac Lab 的环境步进旁增加相应采集器，但官方算法直接接入的是 mjlab/MuJoCo Warp，两个框架接口不直接通用。若样本来自 Isaac Lab，世界模型学习的是该仿真条件下的动力学，不会自动补偿真实电机/接触误差。

成熟度按用途判断：[官方项目](https://supermimic.github.io/)报告 G1 多种动作跟踪与实机策略部署，支持“特定机器人和任务的短时动力学模型可用于策略训练”；其大规模失败数基准是在训练动作库上统计，不能当未见地形泛化证据。官方用 32 个 50 Hz 控制步（约 0.64 s）的想象段并加 critic，不是任意长轨迹精确预测。对本项目“现成替换 PPO、在任意楼梯可靠工作”没有验证证据；这是研究/工程适配判断，不是全行业成熟度统计。社区 Go2 README 亦明确仅仿真、任务真值感知和配方复现限制。

单次世界模型是否可用不能只看训练 loss：需按回合/地形切分独立验证集，核对触阶、离地/落地、滑移与恢复段的一步/多步误差，观察关键状态和接触后果，并用物理仿真检验优化后的策略。若想象奖励上涨但物理仿真通行率下降，不能认为模型已经成熟。没有通用的“训练到第几轮即完成”阈值，模型和策略仍需交替更新。本轮只复核源码/资料，无新运行结果。

“模型拟合是否只是转移成本”、动力学梯度的价值、官方消融口径与近期研究脉络统一见[总成本与梯度复审](world_model_cost_and_gradients_2026-12-04.md)，不把文献中的吞吐/样本效率倍数视为本项目总耗时收益。

## 上楼梯和越障：按用户目标修订的主路线

之前把首轮建议放在平地动作跟踪；用户明确障碍通行目标后，不应继续把转换参考动作集列为必经步骤。没有 Imgo2 专用专家数据不是普通在线 RL 或任务奖励型世界模型 RL 的开训阻碍。

1. **先定义具体障碍和验收**：单台阶、连续楼梯、跨矮障碍、跨沟、跳跃不是同一控制问题。首轮选低单台阶上楼，核对脚底可达区域、承重姿态、力矩/速度限制与碰撞；课程阶高/踏深需按本体能力设定，不能拿别的机器人通过 18 cm 直接证明本机可达。
2. **普通 RL 基线**：用当前 Imgo2 模型、程序生成地形、前进/登顶任务奖励训练 PPO，不要求动作示范。课程从低阶开始，分别记录到达立板、各脚在高踏面稳定承重、机身越阶与登顶；保留滑移、跌倒、关节饱和和平地指标。历史与视觉的选择需和部署目标一致：Actor 仅本体历史可以研究盲爬；训练期 Critic 的高度扫描并不使部署 Actor 自动获得前方地形信息。
3. **世界模型候选**：借用 SuperMimic 的交替采样/拟合/短时 BPTT 框架，策略目标改成任务回报；这是算法扩展，不是原始动作跟踪任务原样配置。动力学条件应包含足以区分接触后果的地形信息，如局部高度场/几何和相对位置；想象时也须随预测位姿更新地形查询/观测。相同身体状态和动作在平地与楼梯会有不同后果，不能只用平地 `f(s,a)` 覆盖任意障碍。成功判据可保持离散，但通过世界模型求梯度的优化项需要可用的可微表达；保留物理仿真成功率作验收。
4. **交互数据在线产生**：每控制步保存实际施加动作对应的 `s_t, a_t, s_{t+1}`、地形/环境条件、时间与 reset 标记。初期可用已有可走策略辅助采样，然后持续使用当前策略采集；包括触阶、摆腿、滑移、失败与恢复，不仅录成功片段。参考动作不含控制动作，仍不能代替这些转移。
5. **若确实要示范跟踪**：用适配 Imgo2 的 MPC/轨迹优化生成可行越阶动作，或记录已成功的 RL 策略片段。只有运动学落脚规划不等于动态可执行，需仿真验证。别的构型的关节轨迹仍需重定向。此路线可能有帮助，但没有消除生成/搜索成功动作的成本。

现有证据：[10 帧固定评估](../training/ppo_pyramid_history10_eval_2026-12-03.md)中旧单帧策略独立上楼 139/180，18 cm 子集 11/18，而新 10 帧终点为 0/180、0/18。证明已有仿真链可产生部分上楼行为；不能由此断言奖励或历史输入是失败根因，训练预算/初始化等存在差别。下一步应补逐阶承重与碰撞轨迹、同预算对照，而不是把缺示范集当作当前失败解释。

用户已确认已有可用 PPO 训练部署链，直接以其为基线，在独立实验中比较含地形条件的世界模型算法，不要求重搭或重新证明 PPO 流程。没有承诺加速或实机通行。本节是设计建议，未新跑回放/训练。

## 可选的参考动作跟踪实验

1. 如果另外验证原始 SuperMimic 动作跟踪链，先选站立与单一前进片段，保留现有 PPO 作对照。此小实验不是障碍策略的必要前置；参考动作转换属于可选分支。
2. 使用唯一源 `imgo2_description/` 的模型，核对 MJCF 与当前训练 URDF 的物理/控制契约，适配四足训练 spec。不可为兼容第三方而改原模型关节轴符号、限位或引入模型副本。
3. 将新数据的根位姿、关节角/速度按名称映射，通过 Imgo2 自身 FK 生成目标格式所需各身体状态；转换四元数和速度坐标系，补齐各身体速度，检查时间差分/循环边界。用当前模型重算参考身体轨迹，记录与旧足端字段的差异。
4. 做运动学回放、足底净空/滑动/关节限位检查，再做有界的 PD 动态跟踪和短训练。训练时从仿真在线采集真实控制动作与状态转移；可以用已验证策略增加覆盖，但不能只保存“成功走路”而完全缺少恢复/扰动样本。
5. 检查一步/多步预测、分接触阶段的误差，以及想象奖励与物理仿真回报是否一致；同硬件比较墙钟、仿真交互数、跟踪误差、摔倒率。通过后再扩展 21 段、公开动捕、地形和实机。

重要兼容边界：社区解析 IK 假设髋外展后大腿关节只存在侧向偏置、膝和足端在特定几何轴线上。当前 Imgo2 MJCF 中 FL_THIGH 的位置为 `0.060 0.0351 0`，FL_SHANK 为 `0 0.0557 -0.22`，没有该格式的足端 site，不能宣称仅换 YAML 即能重定向。优先转换已有 Imgo2 轨迹可避开动物→机器人 IK；以后若引入动物动作，应适配 IK/FK 或使用通用数值 IK，并实测验证。

## 已修复／待修复与限制

- 已修复（文档认知）：区分参考动作与动力学交互，补充本机两批数据清单、现成工程和不可直接套用的几何边界；按用户楼梯/越障目标将任务奖励路线列为主路线，参考动作转换改为可选；无生产代码修复。
- 已验证：42 文件基本格式/有限性，21 份新数据与当前 real URDF 的离线 FK 审计；README 与本记录引用的本地目标检查。
- 待修复／待确认（RESEARCH-SUPERMIMIC-01）：缺障碍世界模型训练环境/预算、Imgo2 训练 spec、地形条件与可微任务目标、身体/动作/时序契约、实际动态回放、短训及 PPO 对照；原始动作跟踪分支另缺 NPZ 转换器。以上补齐前不能标记“Imgo2 已接入或已加速”。
- 工作区已有未提交修改，原样保留。编辑前尝试 `git pull --ff-only`，因 `.git/FETCH_HEAD` 只读失败；未同步远端、提交或覆盖用户已有代码。本轮只增加本记录/结果并局部更新根 README。
