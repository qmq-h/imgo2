# Isaac Lab 四腿关节摩擦默认值

此前只有启动进程设置 `IMGO2_NATIVE_JOINT_FRICTION=1` 时，共享机器人配置才将台架参数写入 PhysX。2026-12-06 按用户决定移除该分支，将原开启分支的三组参数直接写入 `IMGO2_CFG.actuators["legs"]`。Flat、Rough 和楼梯 PPO 的常规训练、回放入口都继承这份资产。需要 Isaac Sim 5 或更高版本。 [资产配置](../../imgo2_rl/source/imgo2_rl/imgo2_rl/assets/imgo2.py)

| 每条腿的关节 | 静摩擦（N·m） | 动摩擦（N·m） | 黏性摩擦（N·m·s/rad） |
|---|---:|---:|---:|
| 髋 | 0.14875 | 0.14875 | 0.10 |
| 大腿 | 0.180 | 0.180 | 0.00 |
| 小腿 | 0.325 | 0.195 | 0.20 |

电机位置控制的标称增益是 `stiffness=25.0`、`damping=0.5`。表中的黏性摩擦由 PhysX 在关节处计算，与控制器的速度反馈增益分开。

本机使用 `env_isaaclab` 的 Python 3.11 和 Isaac Sim 5.1.0，在清除旧环境变量的进程中通过注册名加载 Flat、Rough、StairCourse 三项 PPO 配置，逐组比对三种摩擦和标称 PD。通过楼梯任务的 Gym 入口创建两个 CPU PhysX 环境，reset 后执行四个零动作控制步，奖励和 actor 观测有限。使用 `robot.root_physx_view.get_dof_friction_properties()` 读取两个环境的 12 个关节，按 `robot.joint_names` 与上表逐轴比较，72 个数值全部通过绝对容差 1e−6 的检查。运行 `python3 imgo2_rl/scripts/tools/check_asset_paths.py` 通过。

历史模型按新默认回放时也会使用表内参数。复现旧训练所用动力学应核对该次运行保存的 `params/env.yaml`。本次验证确认了本机参数生效；服务器副本、小幅运动和整机带载实测仍待核对。
