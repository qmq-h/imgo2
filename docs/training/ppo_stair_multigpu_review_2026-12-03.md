# 楼梯 PPO 多卡训练复核

## Imgo2 入口

`train.py` 接受 `--distributed`，由 `AppLauncher` 读取 `LOCAL_RANK`。每个进程独立使用自己的 `cuda:<local_rank>` 仿真并加载一份 Actor 和 Critic。PPO 在 RSL-RL 中通过 NCCL 同步梯度，使用各卡并行采集的轨迹更新同一策略。`--num_envs` 直接写入各进程的场景配置。此前训练服务器的版本记录为 Isaac Lab 2.3.2.post1 和 RSL-RL 3.0.1。 [Imgo2 训练入口](../../imgo2_rl/scripts/rl_lab/ppo/train.py#L129) · [训练机环境记录](ppo_stair_course_2026-12-01.md#2026-12-03-服务器同步与正式开训) · [Isaac Lab 2.3 多卡说明](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/features/multi_gpu.html) · [RSL-RL 3.0.1 Runner](https://github.com/leggedrobotics/rsl_rl/blob/v3.0.1/rsl_rl/runners/on_policy_runner.py)

在 Linux 同机两卡、已激活可用的 Isaac Lab Python 环境时，从 `imgo2_rl/` 目录做四轮双卡短检，示例每卡 64 个环境。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/rl_lab/ppo/train.py --task Imgo2-stair-course-ppo --headless --distributed \
  --num_envs 64 --max_iterations 4 --run_name stair_multigpu_smoke
```

每个环境每轮 24 个控制步。单卡 4096 环境与双卡每卡 2048 环境均为每轮 98,304 步。双卡每卡 4096 环境为每轮 196,608 步，四卡每卡 4096 环境为每轮 393,216 步。增加总环境数会增大每轮采样批次，应同时看总采样步数、实际每秒吞吐和固定评估分数。

## PPO 在哪一步同步

2026-12-04 复核训练机所用 RSL-RL 3.0.1。`OnPolicyRunner` 从 `WORLD_SIZE` 判断进程数，多卡时用 NCCL 建组。开始采样前，rank 0 广播 Actor–Critic 参数。各卡仿真自己的环境，各自保存轨迹、计算优势和 PPO 损失。每个小批次执行 `loss.backward()` 后，`reduce_parameters()` 用 `all_reduce(SUM)` 把各卡梯度求和并除以进程数，再由每张卡各自裁剪梯度并执行 `optimizer.step()`。自适应学习率也由主进程统一。全体进程因此使用同一次梯度更新，rank 0 保存训练 checkpoint。 [RSL-RL Runner](https://github.com/leggedrobotics/rsl_rl/blob/v3.0.1/rsl_rl/runners/on_policy_runner.py) · [RSL-RL PPO 更新](https://github.com/leggedrobotics/rsl_rl/blob/v3.0.1/rsl_rl/algorithms/ppo.py)

例如两卡针对某一个参数的局部梯度分别为 0.2 与 0.6，归约后各卡拿到 0.4，再由 Adam 用这个梯度更新。仿真、奖励、Actor、Critic 和 PPO 更新无需为同机多卡另写代码。训练入口的日志与续训文件隔离仍需双卡验证。

按源码顺序阅读：[Imgo2 选择各进程的 CUDA 设备](../../imgo2_rl/scripts/rl_lab/ppo/train.py#L149) → [实例化 RSL-RL Runner](../../imgo2_rl/scripts/rl_lab/ppo/train.py#L218) → [RSL-RL 3.0.1 建立多卡通信](https://github.com/leggedrobotics/rsl_rl/blob/v3.0.1/rsl_rl/runners/on_policy_runner.py#L326) → [PPO 调用同步后再更新参数](https://github.com/leggedrobotics/rsl_rl/blob/v3.0.1/rsl_rl/algorithms/ppo.py#L343) → [`reduce_parameters()` 中的求和与取平均](https://github.com/leggedrobotics/rsl_rl/blob/v3.0.1/rsl_rl/algorithms/ppo.py#L402)。本机 `env_isaaclab` 安装的 RSL-RL 5.0.1 也使用 `rsl_rl/runners/on_policy_runner.py` 和 `rsl_rl/algorithms/ppo.py`，可搜索 `_configure_multi_gpu` 和 `reduce_parameters`。

## Go2 Mixed 入口

`go2_rl_lab.sh --train-distributed` 按 `CUDA_VISIBLE_DEVICES` 创建进程，通过 `torch.distributed.run` 传入 `--distributed`。普通 PPO 使用 `--task go2-mixed`，同样按每个进程解释 `--num_envs`。代码与作者示例均使用同机多卡。 [Go2 启动脚本](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/go2_rl_lab.sh#L64) · [Go2 训练说明](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/README.md)

## 验证状态

已静态核对启动参数、任务注册、设备选择、梯度归约和采样量。`nvidia-smi -L` 在本机返回 9，无法连接 NVIDIA 驱动。未启动分布式训练，训练代码无修复。

待在 Linux 双卡机完成短检，核对两卡利用率、同步更新和 rank 0 保存的 checkpoint，再测同环境总数与每卡相同环境数两组吞吐。Imgo2 目前每个进程独立计算日志目录的时间戳，而且都保存 `params/`，warm start 时还写入 `warm_start.json`。两进程同秒启动可能写入同一文件，跨秒进入主函数会产生不同的目录。正式从旧 `model_11000.pt` 多卡热启前，核对目录、写入与加载行为，必要时统一运行目录并将写入限制在主进程或各自的 rank 子目录。 [目录与文件写入](../../imgo2_rl/scripts/rl_lab/ppo/train.py#L158) · [Warm start 与配置写入](../../imgo2_rl/scripts/rl_lab/ppo/train.py#L228)
