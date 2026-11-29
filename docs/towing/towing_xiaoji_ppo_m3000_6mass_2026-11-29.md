# 新 PPO + towing model3000：6 档质量（对齐 v6）测试（2026-11-29）

> 上一轮 [5 档测试](towing_xiaoji_ppo_m3000_2026-11-29.md) 用的是 5/10/15/25/30 kg；
> 本轮按 v6 的质量档补齐为 **5/10/15/20/25/30 kg**，其余工况与 v6 完全一致，
> 用来回答“跟速是否和上一版结论对得上”。数据在
> [data/xiaoji_ppo_m3000_6mass_2026-11-29](data/xiaoji_ppo_m3000_6mass_2026-11-29)。

## 0. 跑的是什么

- 代码/模型：`imgo2_real@7507902`；`imgo2_description/urdf/imgo2_real.urdf`（xiaoji 新几何）。
- 冻结低层：`imgo2_deploy/ros2_ws/policy/imgo2/ppo/policy.pt`（`329e993a…`，45→12）。
- 上层：`imgo2_deploy/ros2_ws/policy/imgo2/towing/model_3000.pt`（v6：帧 57 / 动作 12）。
- 测试台：`play_towing_test.py --dump-latent`，60 列 × 20 行 = 1200 env；
  速度 0.5/1.0 m/s × 质量 5/10/15/20/25/30 kg（`slot % 6`）；无小车 12.5%；
  `--stop-progress 10`；station 1 s + tow 24 s + coast 5 s；实测 **7007 s ≈ 1 h 57 min**。
- run 目录：`imgo2_rl/logs/towing/play_test/xiaoji_ppoupper_m3000_m5to30_6mass_latent_20261129/`。

**任务口径（v2）0/1050**，仍是 JNT（`startup_joint_error` 1050、`stop_joint_error` 1020）
未标定；判定码 `JOINT_ERROR 1001 / FALL 47 / LANE_DEVIATION 2 / NA 150`：

| 档 | 速度跟随 | 横向/朝向 | 关节静差 | 启停冲击 | 不翻车 | 任务通过 |
|---|---|---|---|---|---|---|
| 小车（≤15 kg，n=523） | 413 | 523 | 0 | 523 | 523 | 0 |
| 重车（>15 kg，n=527） | — | 478 | 0 | 527 | 480 | 0 |

## 1. 跟速：与 v6 逐质量对照

| 质量 | 本轮比值 | 本轮 MAE | 本轮跌倒 | v6 比值 | v6 MAE | v6 跌倒 | 旧参考 PPO 比值 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 kg | 0.953 | 0.045 | 0.0% | 0.959 | 0.046 | 0.0% | 0.799 |
| 10 kg | 0.947 | 0.057 | 0.0% | 0.961 | 0.053 | 0.0% | 0.752 |
| 15 kg | 0.944 | 0.065 | 0.0% | 0.939 | 0.067 | 0.0% | 0.731 |
| 20 kg | 0.946 | 0.072 | 0.0% | 0.930 | 0.084 | 1.0% | 0.640 |
| 25 kg | **0.933** | **0.079** | 4.6% | 0.846 | 0.123 | 2.5% | 0.587 |
| 30 kg | 0.801 | 0.157 | **21.6%** | 0.819 | 0.134 | 4.0% | 0.505 |

- **小车档（≤15 kg）速度通过 413/523 = 79.0%**（v6 同质量 450/600 = 75.0%；旧参考 PPO 63/600 = 10.5%）。
- 按速度拆：0.5 m/s **167/261 = 64.0%、MAE 0.036**（v6 177/300 = 59.0%、MAE 0.046）；
  1.0 m/s **246/262 = 93.9%、MAE 0.077**（v6 273/300 = 91.0%、MAE 0.067）。
- 5/10/15/20 kg 的比值与 v6 差 ≤0.016，20 kg 还更好（0.946 vs 0.930，MAE 0.072 vs 0.084）；
  25 kg 明显更好（+0.087、MAE −0.044）；30 kg 比值低 0.018。
- **和 11-15 的结论对得上**：跟速水平与 v6 同档、远高于旧参考 PPO。

| 地形 | 本轮比值 | 本轮 MAE | 本轮跌倒 | v6 比值 | v6 跌倒 |
|---|---:|---:|---:|---:|---:|
| 平地 | 0.990 | 0.033 | 0.0% | 0.978 | 0.0% |
| 5° | 0.990 | 0.053 | 0.0% | 0.958 | 0.0% |
| 10° | 0.943 | 0.107 | **10.6%** | 0.945 | 6.5% |
| 减速带 | 0.927 | 0.077 | **9.4%** | 0.914 | 0.0% |
| 波浪 | 0.857 | 0.135 | **6.1%** | 0.881 | 1.0% |

结论：**跟速结论与上一版几乎一致**（排序、量级、速度档差异都相同），差异集中在
**30 kg / 减速带 / 10° / 波浪的跌倒率**，已列为 README 的 TOW-XIAOJI-01。

![speed](data/xiaoji_ppo_m3000_6mass_2026-11-29/speed_ratio_by_mass.png)

## 2. latent（6 档，与 v6 同为 6 个质量类）

| 阶段 | 分组 | 本轮 η²max | 本轮 LOO | 多数类 | v6 η²max | v6 LOO |
|---|---|---:|---:|---:|---:|---:|
| station | 连接类型 | 0.769 | 0.689 | 0.400 | 0.989 | 0.669 |
| station | 质量档 | 0.201 | 0.234 | 0.167 | 0.220 | 0.218 |
| station | 坡度量级 | 0.003 | 0.131 | 0.300 | 0.056 | 0.046 |
| tow | 连接类型 | 0.066 | 0.448 | 0.400 | 0.032 | 0.424 |
| tow | 质量档 | 0.091 | 0.227 | 0.167 | 0.150 | 0.321 |
| tow | 坡度量级 | 0.291 | 0.401 | 0.300 | 0.593 | 0.476 |
| tow | 速度档 | 0.342 | **0.878** | 0.500 | 0.574 | **0.937** |
| coast | 连接类型 | 0.110 | 0.515 | 0.400 | 0.045 | 0.418 |
| coast | 质量档 | 0.075 | 0.229 | 0.167 | 0.123 | 0.256 |
| coast | 坡度量级 | 0.048 | 0.298 | 0.300 | 0.323 | 0.431 |
| coast | 速度档 | 0.075 | 0.718 | 0.500 | 0.080 | 0.704 |

- 与 11-15 的定性结论一致：**station 绳/杆可分**（η² 0.77、LOO 0.69）、质量只在 rigid 内可见
  （5 档那轮实测 rigid η² 0.873、绳 0.013/0.034）、tow 连接/质量弱、**速度可分**、地形中等。
- 数值上 tow 的地形/速度 η² 比 v6 低（本轮 0.291/0.342 vs 0.593/0.574），但 LOO 仍明显高于多数类，
  且 6 档与 6 档可比；v6 的 0.593 主要来自 15° 块，本分支已没有 15°/20°。
- 图：[latent PCA 连接](data/xiaoji_ppo_m3000_6mass_2026-11-29/latent_pca_connection.png)、
  [质量](data/xiaoji_ppo_m3000_6mass_2026-11-29/latent_pca_mass.png)、
  [地形](data/xiaoji_ppo_m3000_6mass_2026-11-29/latent_pca_terrain.png)；
  明细：[latent_eta.csv](data/xiaoji_ppo_m3000_6mass_2026-11-29/latent_eta.csv)、
  [latent_points.csv.gz](data/xiaoji_ppo_m3000_6mass_2026-11-29/latent_points.csv.gz)。

## 3. 限制

- 新几何 + 新 PPO 与 v6（旧几何）不是严格 A/B；跟速差异小，跌倒差异可能来自几何或低层。
- 任务口径 JNT 阈值未标定，`0/1050` 不是验收结论。
- 每个 cell 只落一种 (速度, 质量) 组合；判读按分档聚合。
- 本轮没有 `--latent-trace`，latent 是阶段均值，不能看突变后的逐步恢复。

## 4. 复现

```bash
cd /root/Desktop/imgo2
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/towing/play_towing_test.py \
  --headless --num-envs 1200 \
  --velocities 0.5 1.0 --cart-masses 5 10 15 20 25 30 \
  --no-cart-fraction 0.125 --stop-progress 10 --tow-duration 24 --coast-duration 5 \
  --write-csv none --compact-log \
  --policy ppo --policy-checkpoint imgo2_deploy/ros2_ws/policy/imgo2/ppo/policy.pt \
  --upper-checkpoint imgo2_deploy/ros2_ws/policy/imgo2/towing/model_3000.pt \
  --dump-latent \
  --output-dir imgo2_rl/logs/towing/play_test/xiaoji_ppoupper_m3000_m5to30_6mass_latent_20261129

python3 imgo2_rl/scripts/tools/export_play_test_archive.py \
  --run imgo2_rl/logs/towing/play_test/xiaoji_ppoupper_m3000_m5to30_6mass_latent_20261129 \
  --output docs/towing/data/xiaoji_ppo_m3000_6mass_2026-11-29 --policy-name xiaoji_ppo_m3000_6mass

MPLCONFIGDIR=/tmp/mpl python3 imgo2_rl/scripts/tools/plot_play_test_archive.py \
  --archive docs/towing/data/xiaoji_ppo_m3000_6mass_2026-11-29 --phase tow \
  --compare-summary docs/towing/data/towing_comprehensive_2026-11-15/summary.csv \
  --compare-policy v6_m2000_50hz
```
