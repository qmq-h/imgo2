# HIMLoco 正常行走开训前复审：算法、奖励与 PPO 对照

核对日期：2026-11-30。本轮用户希望先训练一版正常行走的 HIMLoco，要求检查算法与奖励，并判断能否直接开始；同时询问 PPO 楼梯策略能否兼顾平地。本轮做审阅和 CPU 验证，不修改生产训练/部署实现，不启动 Isaac 或正式训练。

## 结论与状态

**不建议按当前默认 HIM 配方直接开始长训练。** PPO/HIM 的优化框架与超参数没有发现需要整体重写的问题；真正的前置是修复历史初始化/跨回合缓存，再明确正常行走的地形、指令、奖励和失败终止。估计器 loss 日志也应修正，避免误读曲线。

**已修复：** 无生产代码修复；本轮补齐可复现审阅工具、4 项 CPU 运行测试和维护记录。**已完成验证：** 实际 HIM 网络与算法两轮合成 rollout/update、GAE 终止边界、Actor 与估计器梯度隔离、checkpoint/优化器重载；静态导出当前 HIM/PPO 奖励与配置差异。通过这些测试只证明受测 CPU 数值链路可执行，不证明策略会走路或可直接长训。

**待修复／待确认：** 历史缓冲、日志返回值；独立正常行走任务、明确失败终止、奖励/命令选择、实际配置构造和小环境短训、新策略正式导出与部署一致性、平地/轻粗糙多初态回放。本轮不能用来源未知旧 `himloco.pt` 的表现推断本次从零训练必然失败。

本地工作树原有改动保留。`git pull --ff-only` 因 `.git/FETCH_HEAD` 只读失败；以本地源码为准，未提交或推送。

## 算法链路的核对与 CPU 结果

源码位于 `imgo2_rl/scripts/rl_lab/rl_lab/`。网络是当前帧 45 维加过去 5 帧，共 270 维历史 → 估计器输出 3 维速度与 16 维 latent → 当前帧 + 估计值构成 64 维 Actor 输入 → 12 维动作。Critic 使用特权观测。

- HIM 的 clip=.2、gamma=.99、lambda=.95、5 epochs/4 minibatches、LR=.001/adaptive KL=.01、entropy=.01、value coefficient=1、grad norm=1 与当前 PPO Runner 声明一致；512/256/128 ELU 网络和初始 std=1 也相同。区别包括估计器、rollout 与输入，不能仅用算法名称解释表现。
- 逐项对照了本机实际安装的 `rsl_rl/algorithms/ppo.py`，HIM 的 clipped surrogate、clipped value、GAE 和 timeout 奖励补值采用相同基本形式。timeout 使用当前 value 补值也出现在安装的 PPO 中，不能当作本仓库 HIM 独有错误。
- 当前 Actor 推理 detach 估计器，估计器由速度监督和对比损失单独更新。CPU 确认 Actor 反传不产生估计器梯度，不能因 PPO optimizer 参数列表包含估计器，就断言它被两个损失错误更新。
- 实际运行 16 环境 × 8 步 × 2 轮，保持默认 512/256/128 网络、45/270/235/12 维和 5×4 minibatch 更新；两轮所有返回 loss、参数和受测梯度有限，Actor、Critic、Estimator 均发生更新。235 维 critic 为合成输入，不是本轮 Isaac 实测维数。
- 独立枚举 GAE 和返回值一致，终止后不跨回合传播优势；checkpoint 重载恢复 Actor 推理，固定输入 max diff=0，并恢复两套 Adam 状态。这里测试训练 checkpoint，没有绕过正式 `play.py` 导出部署策略。

可复现入口：[CPU 测试](../../imgo2_rl/tests/test_himloco_algorithm_runtime.py)。使用实际源码模块，隔离 Isaac 的包级导入；没有重写算法替代被测实现。

## 必须处理的问题与需要澄清的设计

### 历史边界：确定的实现问题，P1

`wrapper/himloco_vec_env_wrapper.py:123` 调用底层 reset 后未填充 policy/critic 首帧，而 runner 从零缓存开始；`:193–201` 显式 reset 返回单帧 45 维且未维护 270 维缓存；`:279–286` 拼历史时未清理 done 环境的旧回合信息。现有 CPU 诊断实际执行 step/reset 复现后两项，首帧问题经源码确认。

修法应统一初始化/显式 reset 返回的历史接口，并只清理 done 环境的旧历史；终止前学习 target 单独保留。应验证正常环境历史连续、终止环境不串回合、首帧有效，再进入仿真短训。仅改 C++ YAML 不能解决这些问题。

### loss 日志：确定的实现问题，P2

`algorithms/him_ppo.py:192` 返回末 minibatch 的 estimation/swap loss，而非已经算好的均值。CPU 运行第一轮实际 estimation 均值约 0.00904131，返回约 0.00977326；第二轮均值约 0.00965546，返回约 0.01070162。这是日志口径问题，不是已证实的步态失败根因。修为均值后验证 runner/TensorBoard 记录。

### `3:48` target：补充更正，不能单凭不等价认定 bug

前轮对话将 target 不等于下一帧 policy 作为缺陷描述，归因过强。本轮对照[作者 estimator](https://raw.githubusercontent.com/Sage-PhysicalAI/HIMLoco/main/rsl_rl/rsl_rl/modules/him_estimator.py)和[作者环境观测构造](https://raw.githubusercontent.com/Sage-PhysicalAI/HIMLoco/main/legged_gym/legged_gym/envs/base/legged_robot.py)，确认作者同样使用 `critic[:,3:48]`；原布局也把 commands 放在最前、速度放在 45:48。这个切片可刻意排除指令并加入特权速度，不要求逐字段等于 policy。访问日期 2026-11-30。

当前本地 target 确实包含角速度、重力、q/dq、上一动作和线速度，且 critic dq scale=1、policy dq=.05；critic q/dq 也未显式采用 policy 的 joint_names，实际顺序需运行时核对。作为独立 target encoder 的输入，排序/缩放不同并不自动构成训练错误。速度监督取 45:48（2 倍线速度并有噪声），Actor 接收同一估计器的输出，可构成一致约定。

因此，本轮**不建议为了与 PPO 对齐而机械修改切片或速度乘除系数**。先明确保留上游特权 target 设计并记录字段/尺度；若另选“预测下一帧 policy”的目标，才需显式传 next_policy 或统一前缀后改切片，并重新训练。现有诊断脚本把 policy prefix 作为比较对象，其退出 0 只证明不等价和缓存问题被复现，不能证明上游 target 设计错误。HIM-TRAIN-01 的确定修复部分为历史边界，target 部分改为语义核对事项。

### 其他边界

`normalize_obs=False` 当前与实际行为一致；网络构造把该参数放在 kwargs 中忽略，没有真正启用运行归一化，不能把参数改成 True 就当功能生效。当前不是启训阻塞项。默认 privileged_history_length=0 与现有终止观测接口匹配，首轮不任意改变它。

## 奖励逐项对照

下表是当前源码声明，非旧 checkpoint 保存配方。机器可读完整结果：[配置审计 JSON](himloco_walking_config_audit_2026-11-30.json)，由[标准库工具](../../imgo2_rl/scripts/tools/audit_himloco_walking_config.py)从 AST 读取，没有导入 Isaac。

| 项目 | 当前 PPO | 当前 HIM | 正常行走首轮建议 |
|---|---:|---:|---|
| xy 跟速 | 1.5 | 1.5 | 可保留 |
| yaw 跟速 | 2.0 | 0.6 | 若与 PPO 做基线对照，先一致；两者命令模式也要一致 |
| 身体高度 | −16，目标 .30 m | −10，目标 .30 m | 可先对齐 PPO，查看实际高度误差；不能仅凭负权重判断强弱是否合适 |
| 摆动足机身系高度 | −4，目标 −.23 m | −5，目标 −.20 m | 优先用 PPO 的已用参数作基线，HIM 原目标同姿态下高 3 cm、权重绝对值更大；这不是 20/23 cm 离地净空 |
| 足端滞空 | 1.6，阈值 .5 s | 1，阈值 .5 s | 若对照可先一致；.5 s 是共享配方选择，不能据此验收步频，后续按落地时序消融 |
| 足端滞空/接触时长方差 | −5 | −8 | 可先对齐，避免同时改变步态时序偏好 |
| 足端滑移 | −.05 | −.05 | 保留 |
| 足端触地力 | −.025 | −.02 | 可先一致，按实际奖励贡献和冲击判断 |
| 机身 z 速度 | −5 | −2 | 可先对齐，检查垂向弹动；这只是首轮候选 |
| 水平姿态/xy角速度 | −5 / −.05 | −5 / −.05 | 相同，可保留 |
| hip 偏离默认角 L1 | −1 | 0 | HIM 没有单独髋偏差约束；可先沿用 PPO，再观察转向和侧向能力 |
| 对角 joint_mirror | −1，仅 thigh/shank | −1，包含 hip | 正常行走基线建议与 PPO 一样先排除 hip |
| 动作差/扭矩/加速度/功率 | −.01 / −2.5e−6 / −5e−9 / −2e−5 | 相同 | 无需因选 HIM 就重设 |

`joint_mirror()` 直接惩罚两组角度数值之差，没有左右符号变换；同样绝对值的对称 hip 外展可能被惩罚。它不是严格的几何镜像项，也不是模型轴向错误。移除 hip 与现有 PPO 对齐较合理，之后需要实际转向/侧移数据评估。不能由此断言旧策略不合适只由该项引起。

`feet_air_time()` 只在首次落地给 `(air_time−threshold)`，不是要求每次必须腾空 .5 s；方差项也不直接规定对角相位。当前 PPO 已有可用结果，仍不意味着这些共享奖励是最优配方。初次 HIM 不宜同时重新发明奖励、改变地形并更换算法，优先在可控任务上比较。

## 环境、动作与部署：比超参数更大的差异

- **地形并不相同。** HIM 继承本机 Isaac Lab 默认正/反金字塔阶高 5–23 cm，未像 PPO 覆盖为 2.5–8 cm；初始 max_init_terrain_level=5，课程也非从纯平地起步。不能将当前 rough HIM 叫作“正常平地行走首训”。安装路径与地形依据见[同日楼梯复审](blind_stairs_algorithm_review_2026-11-30.md)。
- **命令不相同。** PPO 关闭 heading_command、vx/vy/wz=±1.2/±.8/±1；HIM 保留父配置 heading_command=True、rel_heading_envs=1，范围±1/±1/±1.5，实际 yaw 由目标航向误差产生。首轮需明确直行/转弯/起停覆盖，不能只看标称范围。
- **缺少失败终止是共同问题。** 两者 illegal_contact 都关闭。正常行走新任务应选择合适的 base/姿态失败终止，给跌倒重新开始的机会，并单独报告跌倒率；不要把走满20秒当成稳定。
- **动作接口仅部分相同。** 关节顺序 FL/FR/RL/RR、默认0/.87/−1.82、scale=.125/.25/.25、位置目标 clip±3 都相同；PPO wrapper 另裁原始 action±3，HIM wrapper 不做这一层。它不是数值上相同的裁剪，应明确新训练和部署采用哪一条契约。
- **rollout=24 与 100。** 相同4096环境下每轮分别98304与409600条transition，HIM每轮样本是PPO的4.17倍。100不是已确认bug；训练轮数和耗时不能直接等量比较。
- **旧部署配置不能照抄给新策略。** 本轮实读 `imgo2_deploy/ros2_ws/policy/imgo2/himloco/config.yaml`，mapping 已为0..11、PD已为25/.5，不能再沿用11/5旧记录称它仍左右交换或PD不一致。但默认角仍不同，commands_scale=[2,2,.25]（训练为原指令）、torque_limits=33.5（训练23.7），原始动作clip±100，与训练位置目标裁剪阶段不同。旧权重 SHA-256 仍为 `d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509`；其训练来源未知，不通过改现有 YAML 来声称修好了旧权重。

## 适合第一版正常行走的路线

1. 先修历史接口与日志均值，明确保留上游特权 target 设计还是另换目标。
2. 新增独立 flat HIM 训练/回放任务与实验目录，保留原任务。Actor 保持45维单帧、6帧历史；若去掉 Critic height_scan 则通常为48维，必须以实际观测管理器输出核对。估计器速度切片仍需对应45:48。这里是拟议任务，尚未注册，不能直接运行不存在的任务名。
3. 以 PPO 正常行走配方作为奖励/动作/命令的对照起点，主要先避免更高摆动足目标和 hip 同角约束；保留随机化/噪声的明确配置与适当失败终止。新结构从零开 run，无需 AMP 动作数据，不普通 resume 旧 PPO 或来源不明 HIM。
4. 先在 Isaac 构造小环境，核对首次观测、done/reset、target、动作裁剪和有限 loss，再做有界短训。通过后才开始正常训练，按站立、前后直行、左右转向、弧线、起停分别回放；不能用短训“跑得起来”验收正常步态。
5. 平地行走验证后逐步加入轻粗糙/台阶，始终保留平地样本；后续阶高18 cm专项仍按PPO-STAIR18-01验证。当前未执行上述改造与训练，不存在已验收的新HIM策略。

## 补充：PPO 楼梯策略是否只能在楼梯前使用

不必。PPO 可以在同一策略内学习平地与多高度楼梯，算法名称不限制这一点。只在楼梯上训练或续训时移除平地样本，才容易产生平地高抬腿、跳动或旧能力退化；同一问题也可能发生在 HIM 上。

任务应包含平地、接近首阶、登阶、平台、离开楼梯等状态，并在各课程阶段继续采样已有平地/低阶任务。上楼与平地使用相容的奖励，必要时由训练期特权信息区分净空和姿态要求，不把“面前有楼梯”的人工标志作为部署必需条件。最终分别验收平地与楼梯，以及连续过渡；混合训练提高覆盖，不保证没有性能取舍。

## 复现命令与限制

在仓库根目录运行：

```bash
/usr/bin/python3 imgo2_rl/scripts/tools/audit_himloco_walking_config.py \
  --json docs/training/himloco_walking_config_audit_2026-11-30.json
/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python imgo2_rl/tests/test_himloco_algorithm_runtime.py
/home/tommy0929/miniconda3/envs/env_isaaclab/bin/python imgo2_rl/scripts/tools/check_himloco_training_contract.py
git diff --check
```

解释器为系统 Python 3.10.12、env_isaaclab Python 3.11.15（CPU torch）；这些绝对路径仅记录本机复现环境。静态工具记录训练配置内容哈希。测试不加载真实环境/硬件，不生成部署 `policy.pt`，不改变 PPO/AMP 生产入口；没有 Isaac 构造或短训通过的声明。
