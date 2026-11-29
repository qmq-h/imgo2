# 新 PPO + towing model3000 的全网格测试（2026-11-29）

> 目的：用 `imgo2_real` 上的新底层 PPO 冻结、新训出的 towing 上层 `model_3000`
> 跑一遍 1200 环境全网格，回答两件事：
> ① 每个工况的**速度跟踪效果**如何；② latent 的可分性是否与
> [2026-11-15 的 v6 结论](towing_latent_v6_fall500_2026-11-15.md)一致。
>
> 数据目录：[data/xiaoji_ppo_m3000_2026-11-29](data/xiaoji_ppo_m3000_2026-11-29)。
> 归档由 [`export_play_test_archive.py`](../../imgo2_rl/scripts/tools/export_play_test_archive.py)
> 与 [`plot_play_test_archive.py`](../../imgo2_rl/scripts/tools/plot_play_test_archive.py) 生成。

## 0. 跑的是什么

- 代码：`imgo2_real@e78637b`；模型 `imgo2_description/urdf/imgo2_real.urdf`（xiaoji 新几何）。
- 冻结低层：`imgo2_deploy/ros2_ws/policy/imgo2/ppo/policy.pt`，
  sha256 `329e993a955a2d8235ab1841b20347523ddd4d6fe1b12a50c8d61a0d7a2c4173`
  （`xiaoji/imgo2_real@a03f02b`），45→12 TorchScript。
- 上层：`logs/towing_rl_lab/towing_upper/2026-11-29_13-05-21_xiaoji_ppo_base_20261129/model_3000.pt`
  （已归档到 `imgo2_deploy/ros2_ws/policy/imgo2/towing/model_3000.pt`，10.2 MB，
  sha256 `42d704bfa44464a298face5c5434dc2e306e3fad93de051ddc9b43af7328672b`）
  （3000 轮，v6 契约：帧 57 / 动作 12 / explicit 5 / latent 16）。
- 测试台：`play_towing_test.py --dump-latent`，训练场景 60 列 × 20 行 = **1200 env**；
  速度 0.5/1.0 m/s × 质量 **5/10/15/25/30 kg**（`slot % 5` 轮转）；无小车锚点 12.5%；
  按里程停车 `--stop-progress 10`；station 1 s + tow 24 s + coast 5 s。
- run 目录：`imgo2_rl/logs/towing/play_test/xiaoji_ppoupper_m3000_m5to30_latent_20261129/`。

**任务口径（task v2）总通过 0/1050**，仍然是 JNT（关节静差 0.1/0.3 rad）未标定导致的
（`startup_joint_error` 1050/1050、`stop_joint_error` 1024/1050），不代表这轮整体退步：

| 档 | 速度跟随 | 横向/朝向 | 关节静差 | 启停冲击 | 不翻车 | 任务通过 |
|---|---|---|---|---|---|---|
| 小车（≤15 kg，n=630） | 509 | 630 | 0 | 630 | 630 | 0 |
| 重车（>15 kg，n=420） | —（不判） | 354 | 0 | 420 | 363 | 0 |
| 合计（n=1050） | — | 984 | 0 | 1050 | 993 | 0 |

跌倒共 **57/1050（5.4%）**，判定码 `JOINT_ERROR 984 / FALL 57 / LANE_DEVIATION 9 / NA 150`。

## 1. 速度跟踪（每个工况）

### 按质量（跨地形/速度取中位）

| 质量 | 本轮比值 | 本轮 MAE | 本轮跌倒 | v6 model2000 比值 | v6 跌倒 | 旧参考 PPO 比值 | 旧参考 PPO 跌倒 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 kg | 0.952 | 0.045 | 0.0% | 0.959 | 0.0% | 0.799 | 0.0% |
| 10 kg | 0.947 | 0.057 | 0.0% | 0.961 | 0.0% | 0.752 | 0.0% |
| 15 kg | 0.948 | 0.061 | 0.0% | 0.939 | 0.0% | 0.731 | 0.0% |
| 20 kg | —（本次未测） | — | — | 0.930 | 1.0% | 0.640 | 0.5% |
| 25 kg | **0.927** | 0.085 | 3.3% | 0.846 | 2.5% | 0.587 | 1.5% |
| 30 kg | 0.800 | 0.161 | **23.8%** | 0.819 | 4.0% | 0.505 | 2.0% |

- 小车档（≤15 kg）速度通过 **509/630 = 80.8%**（v6 为 450/600 = 75%，旧参考 PPO 为 63/600 = 10.5%）。
- 按速度拆开（小车档）：**0.5 m/s 208/314 = 66.2%、MAE 0.036**；**1.0 m/s 301/316 = 95.3%、MAE 0.076**。
  同口径 v6 是 0.5 m/s **177/300 = 59.0%、MAE 0.046**、1.0 m/s **273/300 = 91.0%、MAE 0.067**；
  旧参考 PPO 是 **0/300（MAE 0.178）/ 63/300 = 21.0%（MAE 0.204）**。
  ⇒ **低频段比 v6 略好，高速段通过率高 4 个百分点、MAE 略高 9 mm/s**，属于同一档。
- 25 kg 比 v6 明显好（0.927 vs 0.846），但 **30 kg 跌倒率 23.8% vs v6 4.0%**，是本轮最大的退化点。
- 30 kg 的跟速比 0.800 与 v6 0.819 接近，说明不是“跑不动”，而是**跑得动但更容易翻**。

### 按地形（跨质量/速度取中位）

| 地形 | 本轮比值 | 本轮 MAE | 本轮跌倒 | v6 比值 | v6 跌倒 | 旧参考 PPO 比值 |
|---|---:|---:|---:|---:|---:|---:|
| 平地 | 0.989 | 0.034 | 0.0% | 0.978 | 0.0% | 0.757 |
| 5° | 0.989 | 0.057 | 0.0% | 0.958 | 0.0% | 0.767 |
| 10° | 0.944 | 0.089 | **13.9%** | 0.945 | 6.5% | 0.064（原地打滑） |
| 减速带 | 0.923 | 0.080 | **11.2%** | 0.914 | 0.0% | 0.730 |
| 波浪 | 0.858 | 0.133 | 7.2% | 0.881 | 1.0% | 0.686 |

- 跟速（比值）与 v6 基本同档（10° 还从“上不去”变成“能上但会翻”）。
- **跌倒集中在 10° / 减速带 / 30 kg**；v6 在这三处几乎不翻。结合 §2 的 latent 结论，
  这更像是“新 PPO 更敢给速度 + 新几何”的代价，而不是上层没学到东西。
- 图：[speed_ratio_by_mass.png](data/xiaoji_ppo_m3000_2026-11-29/speed_ratio_by_mass.png)；
  逐工况（地形 × 质量 × 速度）明细见 [summary.csv](data/xiaoji_ppo_m3000_2026-11-29/summary.csv)，
  逐 case 见 [cases.csv.gz](data/xiaoji_ppo_m3000_2026-11-29/cases.csv.gz)。

## 2. latent

`--dump-latent` 给的是每 case 三阶段（station/tow/coast）的 16 维 latent **均值**，
不是逐步轨迹；坐标没有物理含义，只看分组可分性。工具：
[`analyze_latent.py`](../../imgo2_rl/scripts/tools/analyze_latent.py)（η² + 留一最近质心），
归档里的表是 [latent_eta.csv](data/xiaoji_ppo_m3000_2026-11-29/latent_eta.csv)。

### tow（牵引段）

| 分组 | 本轮 η²max | 本轮 LOO | 多数类 | v6 η²max | v6 LOO |
|---|---:|---:|---:|---:|---:|
| 连接类型 | 0.047 | 0.467 | 0.400 | 0.032 | 0.424 |
| 质量档 | 0.112 | 0.298 | 0.200 | 0.150 | 0.321 |
| 坡度量级 | 0.322 | 0.402 | 0.333 | 0.593 | 0.476 |
| 速度档 | 0.301 | **0.928** | 0.500 | 0.574 | **0.937** |

### station（静止）

| 分组 | 本轮 η²max | 本轮 LOO | 多数类 | v6 η²max | v6 LOO |
|---|---:|---:|---:|---:|---:|
| 连接类型 | **0.762** | **0.691** | 0.400 | 0.989 | 0.669 |
| 质量档 | 0.223 | 0.278 | 0.200 | 0.220 | 0.218 |
| 坡度量级 | 0.002 | 0.005 | 0.333 | 0.056 | 0.046 |
| 速度档 | 0.003 | 0.208 | 0.500 | 0.002 | 0.520 |

- **绳/杆可分**（η² 0.76、LOO 0.69），与 v6 一致。
- 两种绳仍混在一起：compliant vs inextensible 的二分类 LOO **0.579**，低于多数类 0.667
  （v6：0.514 / 0.667）⇒ **分不开**。
- 质量只在 rigid 内可见：station 各连接内部质量 η² = compliant 0.013 / inextensible 0.034 /
  **rigid 0.873**（LOO 0.605）；v6 为 0.012 / 0.026 / **0.824**（LOO 0.482）⇒ 一致。
- 坡度/速度在 station 都不可分（与 v6 一致）。

### coast（滑行）

连接 0.103/0.474、质量 0.130/0.313、地形 0.059/0.319、速度 0.044/0.591 —— 全部接近多数类，
与 v6（0.045/0.418、0.123/0.256、0.323/0.431、0.080/0.704）同为“弱”。

### decoder 显式估计（tow 阶段，中位绝对误差）

| 量 | 本轮 | v6 | 真值中位 |
|---|---:|---:|---:|
| 机体系 vx | **0.063** | 0.096 | 0.427 m/s |
| 机体系 vy | **0.027** | 0.041 | ~0 |
| ‖F‖ | 4.67 N | **3.57 N** | 10.3 N |

## 3. 与 2026-11-15 结论对照

| 结论 | v6（2026-11-15） | 本轮 | 是否一致 |
|---|---|---|---|
| station 绳/杆可分 | η² 0.989、LOO 0.669 | η² 0.762、LOO 0.691 | **一致**（略弱） |
| station 两种绳混在一起 | 2 类 LOO 0.514 < 多数类 0.667 | 0.579 < 0.667 | **一致** |
| station 质量只在 rigid 可见 | rigid 0.824、绳 0.012/0.026 | rigid 0.873、绳 0.013/0.034 | **一致** |
| tow 连接弱 | 0.032 / 0.424 | 0.047 / 0.467 | **一致** |
| tow 质量弱 | 0.150 / 0.321 | 0.112 / 0.298 | **一致** |
| tow 地形中等 | 0.593 / 0.476 | 0.322 / 0.402 | **方向一致、强度变弱** |
| tow 速度几乎完全可分 | 0.574 / 0.937 | 0.301 / 0.928 | **一致**（η² 弱但 LOO 同档） |
| coast 各项都弱 | — | — | **一致** |

结论：**latent 的定性结论与 11-15 全部对得上**——station 能分绳/杆、分不出两种绳、质量只在
rigid 里有痕迹；tow 阶段连接与质量都弱、地形中等、速度可分。差异只在 tow 地形/速度的 η²
数值（本轮地形标签只有 5 档且没有 15°/20°，v6 的 0.593 主要由 15° 块贡献）。

## 4. 限制

- 本轮是**新几何 + 新 PPO**，v6 是旧几何 + 旧 PPO；跟速/跌倒的差异不能全部归给上层。
- 任务口径 JNT 阈值仍是未标定占位值，`0/1050` 不能当验收结论。
- 每个 cell 只落一种 (速度, 质量) 组合，判读按分档聚合，不能当逐 cell 响应面。
- 质量档本次是 5/10/15/25/30，**没有 20 kg**，与 v6 的六档（5–30 连续档）不是逐档配对。
- latent 是阶段均值；逐步动态（例如质量突变后的恢复）需要 `--latent-trace` 另跑。

## 5. 复现

```bash
# 测试（本机需 GPU/Isaac Lab；本记录只存产物，未在此机重跑）
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/towing/play_towing_test.py \
  --headless --num-envs 1200 \
  --velocities 0.5 1.0 --cart-masses 5 10 15 25 30 \
  --no-cart-fraction 0.125 --stop-progress 10 --tow-duration 24 --coast-duration 5 \
  --write-csv none --compact-log \
  --policy ppo --policy-checkpoint imgo2_deploy/ros2_ws/policy/imgo2/ppo/policy.pt \
  --upper-checkpoint logs/towing_rl_lab/towing_upper/2026-11-29_13-05-21_xiaoji_ppo_base_20261129/model_3000.pt \
  --dump-latent --output-dir imgo2_rl/logs/towing/play_test/xiaoji_ppoupper_m3000_m5to30_latent_20261129

# 归档与图
python3 imgo2_rl/scripts/tools/export_play_test_archive.py \
  --run imgo2_rl/logs/towing/play_test/xiaoji_ppoupper_m3000_m5to30_latent_20261129 \
  --output docs/towing/data/xiaoji_ppo_m3000_2026-11-29 --policy-name xiaoji_ppo_m3000
MPLCONFIGDIR=/tmp/mpl python3 imgo2_rl/scripts/tools/plot_play_test_archive.py \
  --archive docs/towing/data/xiaoji_ppo_m3000_2026-11-29 --phase tow \
  --compare-summary docs/towing/data/towing_comprehensive_2026-11-15/summary.csv \
  --compare-policy v6_m2000_50hz
```
