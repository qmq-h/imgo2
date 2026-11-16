# towing v6 复审（2026-10-24）

## 范围与结论

拉取 origin/main 后 main 从 180a409 快进至 08ea251。同步前本地 README 与同步记录保存到 stash `sync-notes-before-12dim-review-2026-10-24`，原 CMoE stash 保留。

提交实际删除的是 1 维 vx 偏移头，保留 12 维关节残差；并非删除关节动作残差。若目标是后者，当前实现不符合该目标。本轮只复审，没有修改动作设计或源码。

静态检查未发现此次维数迁移的阻断错误：

- policy_frame 的 last_action 从 13 改为 12，帧维数 57；显式估计 5 + latent 16，actor 输入 78；critic 增加 15 维特权信息，合计 72。
- action_dim / raw / processed / previous 均为 12；process_actions 对全部动作 clamp 后乘逐关节 action_scale，apply_actions 将残差加到冻结策略目标，不再丢弃第一维。
- loco_command 从 task_command 复制并裁剪脚本 vx，不再叠加 actor 输出；测试台与运行时也删除偏移计算，保留零值历史指标字段。
- decoder、wrapper、runner 版本和运行时契约均迁移 v6；runner/load 与运行时加载拒绝旧 v5，不能直接续训 model_1300.pt。
- TorchScript 外壳使用 57 维帧、decoder/actor 两套 GRU 和 12 维 actor 输出；源码仍通过 play.py --export 导出。
- 旧 v5 policy.pt 已删除；model_1300.pt 只作历史归档。当前仓库没有可验证的 v6 导出件，必须新 run 重训后导出。部署 config/FSM/reset/动作接线等仍按 TOW-05 跟踪。

## 发现：TOW-V6-REVIEW-01（P2，待修）

位置：`imgo2_rl/scripts/rl_lab/towing/play.py:74`、`:199-202`、`:244-245`。

现象：--export 帮助仍称 58→13；cmd_interval 日志称动作有 13 维，并把 res_x（residual[:, 0]）标作 vx 偏移。v6 的该值实际是首个关节残差，会导致使用者把关节动作误读成速度干预。

根因：提交修改了动作链路与测试台，却没有同步常规 play.py 的帮助/统计说明。相关旧注释也散见 upper_ppo_cfg、upper_env_cfg、decoder 配置与 runtime docstring（79 应为 78），属于说明漂移。

修法建议：同步 57→12 和 12 维纯关节残差的描述；将 res_x 改名或明确为首关节归一化残差，避免继续暗示有速度头。本轮未改源码。完成需要静态检查帮助/标签，并在 torch/Isaac 环境观察实际回放输出。

## 验证及限制

解释器：`C:/Users/qmq/AppData/Local/Programs/Python/Python311/python.exe`（无 torch/numpy）。

- `-X utf8 -m unittest discover -s imgo2_rl/tests -p test_towing_upper_rl_contract.py -q`：65 项，57 通过、8 跳过。
- 同解释器 UTF-8 模式运行 test_towing_play_test.py：168 项，165 通过、3 跳过。两组共 222 通过、11 跳过。
- 全量 `-m unittest discover -s imgo2_rl/tests -q`：689 项、8 errors、88 skipped，未通过。错误涉及缺 numpy/torch、Windows GBK 打印不支持字符，以及 runtime=None 时两项测试未跳过。此结果不能代替远端 pytest，也不能据此认定本次动作迁移存在张量错误。
- 未运行张量前向、TorchScript 导出、训练冒烟、libtorch 或仿真。上述静态一致性结论不代表动态行为或训练效果已验证。完成需要可用 torch/Isaac 环境及 v6 checkpoint。

已完成：远端同步与静态复审。已修复：本轮无新增修复。待修：上述日志/帮助遗漏。待确认：v6 张量推理、重训导出与仿真行为，以及用户所称“去掉动作残差头”是否指实际删除的 vx 偏移头。
