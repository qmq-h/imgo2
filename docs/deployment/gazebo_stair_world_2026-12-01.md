# Gazebo 五档十二阶上楼与下楼场景

`wname:=stair` 在一个 Gazebo Classic 世界中加载五条直线楼梯。每条沿世界 +X 上升 12 次，经过 2.00 m 平台，再下降 12 次并回到地面。踏面深 0.35 m，宽 2.40 m。楼梯之间有 1.60 m 的平地间隔，平台侧边开放。

| 阶高 | 通道中心 y | 平台高 | Gazebo 模型 |
|---:|---:|---:|---|
| 4 cm | 0 m | 0.48 m | `stairs_04cm` |
| 8 cm | 4 m | 0.96 m | `stairs_08cm` |
| 12 cm | 8 m | 1.44 m | `stairs_12cm` |
| 15 cm | 12 m | 1.80 m | `stairs_15cm` |
| 18 cm | 16 m | 2.16 m | `stairs_18cm` |

机器人出生于 `(0, 0, 0.5)` 且朝 +X，正对 4 cm 通道。可在第一条台阶边缘 `x=2.00 m` 之前沿 y 走到别的通道。顶部平台从 `x=5.85 m` 到 `x=7.85 m`，最后一次下阶在 `x=11.70 m` 回到地面。最高一阶的踏面即顶部平台，地面是最后一次下降的落脚面。各通道阶高取自 [PPO 楼梯评估](../training/ppo_stairs_from8000_2026-11-30.md) 使用的五档数值。

## 本机启动

```bash
cd /home/tommy0929/Documents/imgo2/imgo2_deploy/ros2_ws
unset PYTHONHOME PYTHONPATH
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch imgo2_deploy gazebo.launch.py wname:=stair
```

在无显示的终端添加 `gui:=false`。本机安装目录已创建 `stair.world` 到源码的软链接，ROS 2 launch 继续按原规则查找 `worlds/<wname>.world`。其他机器可用现有工作区安装流程刷新 `worlds/`。

从仓库根目录运行 `python3 imgo2_rl/scripts/tools/generate_gazebo_stair_world.py` 重新生成场景。添加 `--check` 可核对当前世界文件与生成结果逐字节一致。

## 验证

系统 `/usr/bin/python3` 已核对五条通道的碰撞和外观一致、踏面连续、顶台长度、十二次上下高度变化，以及与现有 8 cm 世界一致的 ODE 物理参数。源码 `stair.world` 的 SHA-256 为 `00e25967479734d6d7fd5196b38cc4812f4bf84dbe2cc4dab6c909c8ec8adfd7`。

Gazebo 11 的 `gz sdf -k` 通过。ROS 2 Humble 用 `wname:=stair gui:=false` 在独立本机端口启动，`imgo2_gazebo` 出生成功，`joint_state_broadcaster` 激活。用 `gz model -m <模型名> -i` 查询五条楼梯，每条均加载 23 个碰撞体，合计 115 个。验证进程已退出。

**待确认**。GUI 观感、PPO 在五档楼梯的上行、平台过渡和下行能力。测试只覆盖场景与 ROS 启动。本机 Git 元数据只读，`git pull --ff-only` 无法写入 `.git/FETCH_HEAD`。
