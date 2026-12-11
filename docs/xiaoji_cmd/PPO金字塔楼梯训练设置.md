# Imgo2 金字塔楼梯 PPO 训练设置

2026-12-09 本机版本。任务 ID 为 `Imgo2-stair-course-ppo`。一份策略同时练平地指令、凸形上楼、凹形下楼、连续上下楼、停步和踏步上的原地转圈。文末附 Isaac Lab 加载任务得到的默认环境配置全文。服务器上次比对在本轮修改之前。

## 地形、路线与出生

地图有 10 行和 15 列，每格 16 m × 16 m。列 0–5 为平地，6–8 为凸形独立上楼，9–11 为凸形完整上下楼，12–14 为凹形独立下楼。后三组各自覆盖 30、35、40 cm 踏深。中央平台 2 m × 2 m，最高处与最低处相差 2.16 m。行进走廊以中心线为基准，机身允许左右约 0.85 m。

| 难度行 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 每段阶数 | 2 | 4 | 6 | 8 | 10 | 12 | 12 | 12 | 12 | 12 |
| 单级高度 cm | 4 | 4 | 4 | 4 | 4 | 4 | 8 | 12 | 15 | 18 |

![最高档凸凹金字塔碰撞剖面及转圈采样区域](../training/ppo_stair_turn_terrain_2026-12-09.png)

凸形从低处平地向世界 +X 前进。独立上楼到中央顶部即完成，完整路线还须从另一侧下到底。凹形从高处边沿向中央走，约半数回合机头朝上坡，接收负 vx 倒下。楼梯初始机身位置前后 ±0.15 m、左右 ±0.12 m，航向扰动 ±0.12 rad；平地左右 ±0.5 m、航向 ±π。根节点初速度为零，关节复位到默认角度，初始关节速度为零。

## 地形升降与速度扩展

所有楼梯从第 0 行开始，固定高阶出生默认关闭。普通路线按当前难度和路线类型分组，正向、倒退下楼分开。每组累计至少 20 个已结束的普通回合后刷新决策；同一批同时结束的回合全部纳入。成功率 ≥80% 升一级，≤30% 降一级，其余保持。新统计批次形成前沿用该组上一次决策，各环境只在自身重置时移动，单次最多一行。刚启动尚无成绩的组保持当前行；转圈练习不参与这个分母。地形行与这批成功计数属于仿真状态，重新启动仿真会重新积累。

三轴速度均为机身坐标系。线速度单位为 m/s，偏航为 rad/s。默认每个移动段 8 s；平地保留 10% 站立采样。普通楼梯移动时 vy 为 0，正向与倒下共享速度幅值范围，移动航向在目标方向附近随机偏 ±0.08 rad，比例增益 1，纠偏限幅 ±0.5 rad/s。楼梯移动段重新采样时，25% 概率松杆 1–2 s，随后必有移动段；独立转圈开始后纯偏航优先。

| 本楼梯课程轮数 | 平地 vx | 平地 vy | 平地 wz | 楼梯移动速度幅值 | 台阶转圈 wz 幅值 |
|---|---|---|---|---|---:|
| 0–4999 | −0.5～0.5 | ±0.4 | ±1.0 | 0.15～0.35 | 0.50 |
| 5000–6999 | −1～1 | ±0.6 | ±1.5 | 0.15～0.50 | 0.75 |
| 7000–9999 | −1.5～1.5 | ±0.8 | ±2.0 | 0.15～0.75 | 1.00 |
| 10000 起 | −2～2 | ±1.0 | ±3.0 | 0.15～1.00 | 1.50 |

速度阶段在命令重采样时按环境控制步数除以每轮 rollout 长度计算，训练终端用 `[stairs] speed stage` 打印。独立启动或从走路模型 `--resume --warm_start` 时用新增轮数；用 `--resume` 恢复本版 checkpoint 时，从源运行 params/env.yaml 取课程起点。旧 checkpoint 缺少此字段时，从加载点开始新课程。平地水平合速度在各阶段分别限制为 0.5、1、1.5、2 m/s，斜向命令等比例缩放。默认训练 12000 轮，最后一档有 2000 轮。地形升降仍按通过率独立计算。楼梯横移和斜向高速没有纳入本版指令。这些数值表示训练采样范围；各档实际跟踪能力需固定回放测量。

## 台阶转圈

每次独立上楼复位有 30% 概率进入专项，即在均匀列分配下约占并行环境初始采样的 6%。机器人照常从坡脚出发，从上坡普通踏面随机选择一个触发点。机身到达后发 (0, 0, ±wz)，覆盖直行航向纠偏与松杆。左右方向等概率，目标 180°、360° 各半。按连续采样的航向差累加净转角，正反摆动互相抵消。

达到目标角度、仍处于上楼段、水平漂移 ≤0.25 m、至少两脚支撑、机身直立投影 >0.85 时给一次 +5 并结束。专项不要求登顶或下楼；相对起转点漂移 >0.30 m、跌倒和越界会失败。命令跟踪奖励持续计分；纯转时纵向移动奖励关闭。专项单独上报 turn_success_rate。普通上下楼训练和旧固定直行基准保留，旧基准显式关闭转圈、随机停步、速度课程与倒下出生。

## 奖励与终止

| 项目 | 权重或判据 |
|---|---|
| 平面速度、偏航速度跟踪 | +1.5、+1.2 |
| 竖向速度、横滚俯仰角速度 | 平地 −4、−1；楼梯 −0.8、−1 |
| 水平姿态、机身高度 | 平地 −5、楼梯水平姿态 0；高度 −35，目标 0.33 m。楼梯用支撑脚下踏面均高，无支撑时查 base 下方 |
| 关节镜像、足时方差 | 平地 −0.4、−4；楼梯 −0.08、−0.8。对角落脚时序平地 0.05、楼梯 0.01 |
| 动作变化、扭矩、关节加速度、功率 | −0.01、−2.5e−6、−5e−9、−2e−5 |
| 关节偏离、静止姿态、不期望接触、足端过大接触力、滑移 | −0.5、−0.2、−0.5、−0.025、−0.15 |
| 普通滞空、摆足相对机身高度 | +1.2，阈值 0.10 s，适用于独立平地与凸形远接近段；高度项 −4，目标 −0.23 m，仅平地格 |
| 楼梯世界 X 新进度、上楼摆腿、上楼足底净空 | +0.35、+0.8、+0.9；后两项从首阶前 45 cm 起按上楼阶段计分 |
| 平台、较高台阶附加、到底、转圈完成 | 分别 +5、+2（≥15 cm）、+5、+5。平台/到底须四足入区、姿态与支撑条件满足 0.30 s |
| 下楼新踏面落脚 | ≥8 cm 生效，权重 +0.4，每脚首次合格落到更低一级贡献 +0.10 |

移动时间预算 70 s，收到全零指令的楼梯步数从预算中扣除，转圈计入预算。base 非法触地、倾倒、路线越界为失败；平地出界、成功离开楼梯路线、独立登顶、专项转圈完成按相应截断处理。

## 观测、执行器与 PPO

默认 4096 个并行环境，物理步长 0.005 s，控制步长 0.02 s。Actor 45 维包含机身角速度、投影重力、三轴指令、关节位置与速度、上一动作。可选 10 帧拼接为 450 维；Critic 235 维并使用线速度和地形扫描。模型采用 imgo2_description 下的训练 URDF。12 维关节目标位置偏移，髋关节动作缩放 0.125，其他关节 0.25，动作限幅 ±3。名义 PD 为 25/0.5，DCMotor 力矩限值 23.7 Nm、速度限值 30.1 rad/s。髋、大腿、小腿的静/动/黏性摩擦及各传感器、噪声、动作顺序见附录。

训练随机化包括接触材质、base 质量偏移 −1～3 kg、其他刚体质量缩放 0.7～1.3、质心三轴 ±0.05 m、PD 增益缩放 0.5～2。普通间歇推搡和外力事件关闭。

PPO 每轮每环境采样 24 步；默认 12000 轮，每 100 轮保存。Actor/Critic 为 ELU MLP，隐藏层 512/256/128，初始动作噪声标准差 1。学习率 0.001，自适应调度，期望 KL 0.01；clip 0.2，熵系数 0.01，价值系数 1，价值裁剪开启；每批 5 轮、4 个 mini-batch，gamma 0.99、GAE lambda 0.95、最大梯度范数 1。未改 PPO 优化器和部署接口。

## 运行与验证

在仓库根目录、已配置 Isaac Lab 解释器的机器上，训练入口如下。

```bash
bash imgo2_rl/scripts/run_isaaclab.sh imgo2_rl/scripts/rl_lab/ppo/train.py \
  --task Imgo2-stair-course-ppo --headless
```

固定平地、上楼、正下、倒下、停步和转圈应分开测。尤其记录左/右转和 180°/360° 各自的完成率、转圈期间漂移和跌倒率；平地高速记录实速与指令误差。截止本次验证，43 项楼梯单元测试通过，CPU PhysX 15 环境短检与两轮 PPO 更新通过。正式训练和各档实际通过率待验。

2026-12-10 核对普通滞空阈值调整后的从零训练入口。本机 env_isaaclab、CPU、15 环境完成两轮 PPO，产生 model_1.pt；运行 env.yaml 确认普通滞空权重 1.2、阈值 0.10 s、对角落脚权重 0、上楼摆腿权重 0.8。43 项楼梯测试通过。正式策略步态和 0.10 s 对 0.50 s 的同起点收益待验。

## 附录 · 默认环境完整展开

以下为本机通过任务注册入口 parse_env_cfg 解析的 4096 环境默认 YAML，保留继承项、禁用项、事件、传感器、噪声、阈值和资源引用。机器绝对路径仅作为本机解析示例；实际训练启动后的覆盖以该次运行 params/env.yaml 和 params/agent.yaml 为准。

<details>
<summary>展开默认环境 YAML</summary>

```yaml
viewer:
  eye: !!python/tuple
  - 7.5
  - 7.5
  - 7.5
  lookat: !!python/tuple
  - 0.0
  - 0.0
  - 0.0
  cam_prim_path: /OmniverseKit_Persp
  resolution: !!python/tuple
  - 1280
  - 720
  origin_type: world
  env_index: 0
  asset_name: null
  body_name: null
sim:
  physics_prim_path: /physicsScene
  device: cuda:0
  dt: 0.005
  render_interval: 4
  gravity: !!python/tuple
  - 0.0
  - 0.0
  - -9.81
  enable_scene_query_support: false
  use_fabric: true
  physx:
    solver_type: 1
    solve_articulation_contact_last: false
    min_position_iteration_count: 1
    max_position_iteration_count: 255
    min_velocity_iteration_count: 0
    max_velocity_iteration_count: 255
    enable_ccd: false
    enable_stabilization: false
    enable_external_forces_every_iteration: false
    enable_enhanced_determinism: false
    bounce_threshold_velocity: 0.5
    friction_offset_threshold: 0.04
    friction_correlation_distance: 0.025
    gpu_max_rigid_contact_count: 8388608
    gpu_max_rigid_patch_count: 327680
    gpu_found_lost_pairs_capacity: 2097152
    gpu_found_lost_aggregate_pairs_capacity: 33554432
    gpu_total_aggregate_pairs_capacity: 2097152
    gpu_collision_stack_size: 67108864
    gpu_heap_capacity: 67108864
    gpu_temp_buffer_capacity: 16777216
    gpu_max_num_partitions: 8
    gpu_max_soft_body_contacts: 1048576
    gpu_max_particle_contacts: 1048576
  physics_material:
    func: isaaclab.sim.spawners.materials.physics_materials:spawn_rigid_body_material
    static_friction: 1.0
    dynamic_friction: 1.0
    restitution: 1.0
    friction_combine_mode: multiply
    restitution_combine_mode: multiply
    compliant_contact_stiffness: 0.0
    compliant_contact_damping: 0.0
  render:
    enable_translucency: null
    enable_reflections: null
    enable_global_illumination: null
    antialiasing_mode: null
    enable_dlssg: null
    enable_dl_denoiser: null
    dlss_mode: null
    enable_direct_lighting: null
    samples_per_pixel: null
    enable_shadows: null
    enable_ambient_occlusion: null
    dome_light_upper_lower_strategy: null
    carb_settings: null
    rendering_mode: null
  create_stage_in_memory: false
  logging_level: WARNING
  save_logs_to_file: true
  log_dir: null
ui_window_class_type: isaaclab.envs.ui.manager_based_rl_env_window:ManagerBasedRLEnvWindow
seed: null
decimation: 4
scene:
  num_envs: 4096
  env_spacing: 2.5
  lazy_sensor_update: true
  replicate_physics: true
  filter_collisions: true
  clone_in_fabric: false
  robot:
    class_type: isaaclab.assets.articulation.articulation:Articulation
    prim_path: '{ENV_REGEX_NS}/Robot'
    spawn:
      asset_path: /home/tommy0929/Documents/imgo2/imgo2_description/urdf/imgo2_real.urdf
      usd_dir: null
      usd_file_name: null
      force_usd_conversion: false
      make_instanceable: true
      fix_base: false
      root_link_name: null
      link_density: 0.0
      merge_fixed_joints: true
      convert_mimic_joints_to_normal_joints: false
      joint_drive:
        drive_type: force
        target_type: position
        gains:
          stiffness: 0
          damping: 0
      collider_type: convex_hull
      self_collision: false
      replace_cylinders_with_capsules: false
      collision_from_visuals: false
      func: isaaclab.sim.spawners.from_files.from_files:spawn_from_urdf
      visible: true
      semantic_tags: null
      copy_from_source: true
      mass_props: null
      deformable_props: null
      rigid_props:
        rigid_body_enabled: null
        kinematic_enabled: null
        disable_gravity: false
        linear_damping: 0.0
        angular_damping: 0.0
        max_linear_velocity: 1000.0
        max_angular_velocity: 1000.0
        max_depenetration_velocity: 1.0
        max_contact_impulse: null
        enable_gyroscopic_forces: null
        retain_accelerations: false
        solver_position_iteration_count: null
        solver_velocity_iteration_count: null
        sleep_threshold: null
        stabilization_threshold: null
      collision_props: null
      activate_contact_sensors: true
      scale: null
      articulation_props:
        articulation_enabled: null
        enabled_self_collisions: false
        solver_position_iteration_count: 4
        solver_velocity_iteration_count: 1
        sleep_threshold: null
        stabilization_threshold: null
        fix_root_link: null
      fixed_tendons_props: null
      spatial_tendons_props: null
      joint_drive_props: null
      visual_material_path: material
      visual_material: null
    init_state:
      pos: !!python/tuple
      - 0.0
      - 0.0
      - 0.35
      rot: !!python/tuple
      - 1.0
      - 0.0
      - 0.0
      - 0.0
      lin_vel: !!python/tuple
      - 0.0
      - 0.0
      - 0.0
      ang_vel: !!python/tuple
      - 0.0
      - 0.0
      - 0.0
      joint_pos:
        .*_hip_joint: 0.0
        .*_thigh_joint: 0.87
        .*_shank_joint: -1.82
      joint_vel:
        .*: 0.0
    collision_group: 0
    debug_vis: false
    articulation_root_prim_path: null
    soft_joint_pos_limit_factor: 0.9
    actuators:
      legs:
        class_type: isaaclab.actuators.actuator_pd:DCMotor
        joint_names_expr:
        - .*_joint
        effort_limit: 23.7
        velocity_limit: 30.1
        effort_limit_sim: null
        velocity_limit_sim: null
        stiffness: 25.0
        damping: 0.5
        armature: null
        friction:
          .*_hip_joint: 0.14875
          .*_thigh_joint: 0.18
          .*_shank_joint: 0.325
        dynamic_friction:
          .*_hip_joint: 0.14875
          .*_thigh_joint: 0.18
          .*_shank_joint: 0.195
        viscous_friction:
          .*_hip_joint: 0.1
          .*_thigh_joint: 0.0
          .*_shank_joint: 0.2
        saturation_effort: 23.7
    actuator_value_resolution_debug_print: false
  terrain:
    class_type: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.terrain:StairTerrainImporter
    collision_group: -1
    prim_path: /World/ground
    num_envs: 1
    terrain_type: generator
    terrain_generator:
      class_type: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.terrain:StairTerrainGenerator
      seed: null
      curriculum: true
      size: !!python/tuple
      - 16.0
      - 16.0
      border_width: 0.0
      border_height: 1.0
      num_rows: 10
      num_cols: 15
      color_scheme: none
      horizontal_scale: 0.1
      vertical_scale: 0.005
      slope_threshold: 0.75
      sub_terrains:
        layout:
          function: isaaclab.terrains.trimesh.mesh_terrains:flat_terrain
          proportion: 1.0
          size: !!python/tuple
          - 10.0
          - 10.0
          flat_patch_sampling: null
      difficulty_range: !!python/tuple
      - 0.0
      - 1.0
      use_cache: false
      cache_dir: /tmp/isaaclab/terrains
      step_counts: !!python/tuple
      - 2
      - 4
      - 6
      - 8
      - 10
      - 12
      - 12
      - 12
      - 12
      - 12
      step_heights: !!python/tuple
      - 0.04
      - 0.04
      - 0.04
      - 0.04
      - 0.04
      - 0.04
      - 0.08
      - 0.12
      - 0.15
      - 0.18
      tread_depths: !!python/tuple
      - 0.3
      - 0.35
      - 0.4
      flat_fraction: 0.4
      stair_width: 2.4
      approach_length: 2.0
      spawn_x: 1.0
      min_platform_length: 2.0
      min_landing_length: 2.0
      top_start_columns: 3
      ascent_only_columns: 3
    usd_path: null
    env_spacing: null
    use_terrain_origins: true
    visual_material:
      func: isaaclab.sim.spawners.materials.visual_materials:spawn_from_mdl_file
      mdl_path: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl
      project_uvw: true
      albedo_brightness: null
      texture_scale: !!python/tuple
      - 0.25
      - 0.25
    physics_material:
      func: isaaclab.sim.spawners.materials.physics_materials:spawn_rigid_body_material
      static_friction: 1.0
      dynamic_friction: 1.0
      restitution: 1.0
      friction_combine_mode: multiply
      restitution_combine_mode: multiply
      compliant_contact_stiffness: 0.0
      compliant_contact_damping: 0.0
    max_init_terrain_level: 0
    debug_vis: false
  height_scanner:
    class_type: isaaclab.sensors.ray_caster.ray_caster:RayCaster
    prim_path: '{ENV_REGEX_NS}/Robot/base'
    update_period: 0.02
    history_length: 0
    debug_vis: false
    mesh_prim_paths:
    - /World/ground
    offset:
      pos: !!python/tuple
      - 0.0
      - 0.0
      - 20.0
      rot: !!python/tuple
      - 1.0
      - 0.0
      - 0.0
      - 0.0
    attach_yaw_only: null
    ray_alignment: yaw
    pattern_cfg:
      func: isaaclab.sensors.ray_caster.patterns.patterns:grid_pattern
      resolution: 0.1
      size:
      - 1.6
      - 1.0
      direction: !!python/tuple
      - 0.0
      - 0.0
      - -1.0
      ordering: xy
    max_distance: 1000000.0
    drift_range: !!python/tuple
    - 0.0
    - 0.0
    ray_cast_drift_range:
      x: !!python/tuple
      - 0.0
      - 0.0
      y: !!python/tuple
      - 0.0
      - 0.0
      z: !!python/tuple
      - 0.0
      - 0.0
    visualizer_cfg:
      prim_path: /Visuals/RayCaster
      markers:
        hit:
          func: isaaclab.sim.spawners.shapes.shapes:spawn_sphere
          visible: true
          semantic_tags: null
          copy_from_source: true
          mass_props: null
          rigid_props: null
          collision_props: null
          activate_contact_sensors: false
          visual_material_path: material
          visual_material:
            func: isaaclab.sim.spawners.materials.visual_materials:spawn_preview_surface
            diffuse_color: !!python/tuple
            - 1.0
            - 0.0
            - 0.0
            emissive_color: !!python/tuple
            - 0.0
            - 0.0
            - 0.0
            roughness: 0.5
            metallic: 0.0
            opacity: 1.0
          physics_material_path: material
          physics_material: null
          radius: 0.02
  height_scanner_base:
    class_type: isaaclab.sensors.ray_caster.ray_caster:RayCaster
    prim_path: '{ENV_REGEX_NS}/Robot/base'
    update_period: 0.0
    history_length: 0
    debug_vis: false
    mesh_prim_paths:
    - /World/ground
    offset:
      pos: !!python/tuple
      - 0.0
      - 0.0
      - 20.0
      rot: !!python/tuple
      - 1.0
      - 0.0
      - 0.0
      - 0.0
    attach_yaw_only: null
    ray_alignment: yaw
    pattern_cfg:
      func: isaaclab.sensors.ray_caster.patterns.patterns:grid_pattern
      resolution: 0.05
      size: !!python/tuple
      - 0.1
      - 0.1
      direction: !!python/tuple
      - 0.0
      - 0.0
      - -1.0
      ordering: xy
    max_distance: 1000000.0
    drift_range: !!python/tuple
    - 0.0
    - 0.0
    ray_cast_drift_range:
      x: !!python/tuple
      - 0.0
      - 0.0
      y: !!python/tuple
      - 0.0
      - 0.0
      z: !!python/tuple
      - 0.0
      - 0.0
    visualizer_cfg:
      prim_path: /Visuals/RayCaster
      markers:
        hit:
          func: isaaclab.sim.spawners.shapes.shapes:spawn_sphere
          visible: true
          semantic_tags: null
          copy_from_source: true
          mass_props: null
          rigid_props: null
          collision_props: null
          activate_contact_sensors: false
          visual_material_path: material
          visual_material:
            func: isaaclab.sim.spawners.materials.visual_materials:spawn_preview_surface
            diffuse_color: !!python/tuple
            - 1.0
            - 0.0
            - 0.0
            emissive_color: !!python/tuple
            - 0.0
            - 0.0
            - 0.0
            roughness: 0.5
            metallic: 0.0
            opacity: 1.0
          physics_material_path: material
          physics_material: null
          radius: 0.02
  contact_forces:
    class_type: isaaclab.sensors.contact_sensor.contact_sensor:ContactSensor
    prim_path: '{ENV_REGEX_NS}/Robot/.*'
    update_period: 0.005
    history_length: 3
    debug_vis: false
    track_pose: false
    track_contact_points: false
    track_friction_forces: false
    max_contact_data_count_per_prim: 4
    track_air_time: true
    force_threshold: 1.0
    filter_prim_paths_expr: []
    visualizer_cfg:
      prim_path: /Visuals/ContactSensor
      markers:
        contact:
          func: isaaclab.sim.spawners.shapes.shapes:spawn_sphere
          visible: true
          semantic_tags: null
          copy_from_source: true
          mass_props: null
          rigid_props: null
          collision_props: null
          activate_contact_sensors: false
          visual_material_path: material
          visual_material:
            func: isaaclab.sim.spawners.materials.visual_materials:spawn_preview_surface
            diffuse_color: !!python/tuple
            - 1.0
            - 0.0
            - 0.0
            emissive_color: !!python/tuple
            - 0.0
            - 0.0
            - 0.0
            roughness: 0.5
            metallic: 0.0
            opacity: 1.0
          physics_material_path: material
          physics_material: null
          radius: 0.02
        no_contact:
          func: isaaclab.sim.spawners.shapes.shapes:spawn_sphere
          visible: false
          semantic_tags: null
          copy_from_source: true
          mass_props: null
          rigid_props: null
          collision_props: null
          activate_contact_sensors: false
          visual_material_path: material
          visual_material:
            func: isaaclab.sim.spawners.materials.visual_materials:spawn_preview_surface
            diffuse_color: !!python/tuple
            - 0.0
            - 1.0
            - 0.0
            emissive_color: !!python/tuple
            - 0.0
            - 0.0
            - 0.0
            roughness: 0.5
            metallic: 0.0
            opacity: 1.0
          physics_material_path: material
          physics_material: null
          radius: 0.02
  sky_light:
    class_type: null
    prim_path: /World/skyLight
    spawn:
      func: isaaclab.sim.spawners.lights.lights:spawn_light
      visible: true
      semantic_tags: null
      copy_from_source: true
      prim_type: DomeLight
      color: !!python/tuple
      - 1.0
      - 1.0
      - 1.0
      enable_color_temperature: false
      color_temperature: 6500.0
      normalize: false
      exposure: 0.0
      intensity: 750.0
      texture_file: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr
      texture_format: automatic
      visible_in_primary_ray: true
    init_state:
      pos: !!python/tuple
      - 0.0
      - 0.0
      - 0.0
      rot: !!python/tuple
      - 1.0
      - 0.0
      - 0.0
      - 0.0
    collision_group: 0
    debug_vis: false
recorders:
  dataset_file_handler_class_type: isaaclab.utils.datasets.hdf5_dataset_file_handler:HDF5DatasetFileHandler
  dataset_export_dir_path: /tmp/isaaclab/logs
  dataset_filename: dataset
  dataset_export_mode:
    _value_: 1
    _name_: EXPORT_ALL
    _sort_order_: 1
  export_in_record_pre_reset: true
  export_in_close: false
observations:
  policy:
    concatenate_terms: true
    concatenate_dim: -1
    enable_corruption: true
    history_length: 0
    flatten_history_dim: true
    base_lin_vel: null
    base_ang_vel:
      func: isaaclab.envs.mdp.observations:base_ang_vel
      params: {}
      modifiers: null
      noise:
        func: isaaclab.utils.noise.noise_model:uniform_noise
        operation: add
        n_min: -0.2
        n_max: 0.2
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 0.25
      history_length: 0
      flatten_history_dim: true
    projected_gravity:
      func: isaaclab.envs.mdp.observations:projected_gravity
      params: {}
      modifiers: null
      noise:
        func: isaaclab.utils.noise.noise_model:uniform_noise
        operation: add
        n_min: -0.05
        n_max: 0.05
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    velocity_commands:
      func: isaaclab.envs.mdp.observations:generated_commands
      params:
        command_name: base_velocity
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    joint_pos:
      func: isaaclab.envs.mdp.observations:joint_pos_rel
      params:
        asset_cfg:
          name: robot
          joint_names:
          - FL_hip_joint
          - FL_thigh_joint
          - FL_shank_joint
          - FR_hip_joint
          - FR_thigh_joint
          - FR_shank_joint
          - RL_hip_joint
          - RL_thigh_joint
          - RL_shank_joint
          - RR_hip_joint
          - RR_thigh_joint
          - RR_shank_joint
          joint_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          fixed_tendon_names: null
          fixed_tendon_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          body_names: null
          body_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          object_collection_names: null
          object_collection_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          preserve_order: true
      modifiers: null
      noise:
        func: isaaclab.utils.noise.noise_model:uniform_noise
        operation: add
        n_min: -0.01
        n_max: 0.01
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    joint_vel:
      func: isaaclab.envs.mdp.observations:joint_vel_rel
      params:
        asset_cfg:
          name: robot
          joint_names:
          - FL_hip_joint
          - FL_thigh_joint
          - FL_shank_joint
          - FR_hip_joint
          - FR_thigh_joint
          - FR_shank_joint
          - RL_hip_joint
          - RL_thigh_joint
          - RL_shank_joint
          - RR_hip_joint
          - RR_thigh_joint
          - RR_shank_joint
          joint_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          fixed_tendon_names: null
          fixed_tendon_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          body_names: null
          body_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          object_collection_names: null
          object_collection_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          preserve_order: true
      modifiers: null
      noise:
        func: isaaclab.utils.noise.noise_model:uniform_noise
        operation: add
        n_min: -1.5
        n_max: 1.5
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 0.05
      history_length: 0
      flatten_history_dim: true
    actions:
      func: isaaclab.envs.mdp.observations:last_action
      params: {}
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    height_scan: null
  critic:
    concatenate_terms: true
    concatenate_dim: -1
    enable_corruption: false
    history_length: null
    flatten_history_dim: true
    base_lin_vel:
      func: isaaclab.envs.mdp.observations:base_lin_vel
      params: {}
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    base_ang_vel:
      func: isaaclab.envs.mdp.observations:base_ang_vel
      params: {}
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    projected_gravity:
      func: isaaclab.envs.mdp.observations:projected_gravity
      params: {}
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    velocity_commands:
      func: isaaclab.envs.mdp.observations:generated_commands
      params:
        command_name: base_velocity
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    joint_pos:
      func: isaaclab.envs.mdp.observations:joint_pos_rel
      params:
        asset_cfg:
          name: robot
          joint_names: .*
          joint_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          fixed_tendon_names: null
          fixed_tendon_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          body_names: null
          body_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          object_collection_names: null
          object_collection_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          preserve_order: true
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    joint_vel:
      func: isaaclab.envs.mdp.observations:joint_vel_rel
      params:
        asset_cfg:
          name: robot
          joint_names: .*
          joint_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          fixed_tendon_names: null
          fixed_tendon_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          body_names: null
          body_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          object_collection_names: null
          object_collection_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          preserve_order: true
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    actions:
      func: isaaclab.envs.mdp.observations:last_action
      params: {}
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -100.0
      - 100.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
    height_scan:
      func: isaaclab.envs.mdp.observations:height_scan
      params:
        sensor_cfg:
          name: height_scanner
          joint_names: null
          joint_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          fixed_tendon_names: null
          fixed_tendon_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          body_names: null
          body_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          object_collection_names: null
          object_collection_ids: !!python/object/apply:builtins.slice
          - null
          - null
          - null
          preserve_order: false
      modifiers: null
      noise: null
      clip: !!python/tuple
      - -1.0
      - 1.0
      scale: 1.0
      history_length: 0
      flatten_history_dim: true
actions:
  joint_pos:
    class_type: isaaclab.envs.mdp.actions.joint_actions:JointPositionAction
    asset_name: robot
    debug_vis: false
    clip:
      .*: !!python/tuple
      - -3.0
      - 3.0
    joint_names:
    - FL_hip_joint
    - FL_thigh_joint
    - FL_shank_joint
    - FR_hip_joint
    - FR_thigh_joint
    - FR_shank_joint
    - RL_hip_joint
    - RL_thigh_joint
    - RL_shank_joint
    - RR_hip_joint
    - RR_thigh_joint
    - RR_shank_joint
    scale:
      .*_hip_joint: 0.125
      ^(?!.*_hip_joint).*: 0.25
    offset: 0.0
    preserve_order: true
    use_default_offset: true
events:
  randomize_rigid_body_material:
    func: isaaclab.envs.mdp.events:randomize_rigid_body_material
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: .*
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      static_friction_range: !!python/tuple
      - 0.3
      - 1.0
      dynamic_friction_range: !!python/tuple
      - 0.3
      - 0.8
      restitution_range: !!python/tuple
      - 0.0
      - 0.5
      num_buckets: 64
    mode: startup
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_rigid_body_mass_base:
    func: isaaclab.envs.mdp.events:randomize_rigid_body_mass
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - base
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      mass_distribution_params: !!python/tuple
      - -1.0
      - 3.0
      operation: add
      recompute_inertia: true
    mode: startup
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_rigid_body_mass_others:
    func: isaaclab.envs.mdp.events:randomize_rigid_body_mass
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - ^(?!.*base).*
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      mass_distribution_params: !!python/tuple
      - 0.7
      - 1.3
      operation: scale
      recompute_inertia: true
    mode: startup
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_com_positions:
    func: isaaclab.envs.mdp.events:randomize_rigid_body_com
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - base
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      com_range:
        x: !!python/tuple
        - -0.05
        - 0.05
        y: !!python/tuple
        - -0.05
        - 0.05
        z: !!python/tuple
        - -0.05
        - 0.05
    mode: startup
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_apply_external_force_torque: null
  randomize_reset_joints:
    func: isaaclab.envs.mdp.events:reset_joints_by_scale
    params:
      position_range: !!python/tuple
      - 1.0
      - 1.0
      velocity_range: !!python/tuple
      - 0.0
      - 0.0
    mode: reset
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_actuator_gains:
    func: isaaclab.envs.mdp.events:randomize_actuator_gains
    params:
      asset_cfg:
        name: robot
        joint_names: .*
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      stiffness_distribution_params: !!python/tuple
      - 0.5
      - 2.0
      damping_distribution_params: !!python/tuple
      - 0.5
      - 2.0
      operation: scale
      distribution: uniform
    mode: reset
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_reset_base:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.events:reset_course_root
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    mode: reset
    interval_range_s: null
    is_global_time: false
    min_step_count_between_reset: 0
  randomize_push_robot: null
rerender_on_reset: false
num_rerenders_on_reset: 0
wait_for_textures: true
xr: null
teleop_devices:
  devices: {}
export_io_descriptors: false
log_dir: null
is_finite_horizon: false
episode_length_s: 70.0
rewards:
  is_terminated: null
  lin_vel_z_l2:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:lin_vel_z_l2
    params:
      stair_scale: 0.2
    weight: -4.0
  ang_vel_xy_l2:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:ang_vel_xy_l2
    params:
      stair_scale: 1.0
    weight: -1.0
  flat_orientation_l2:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:flat_only_orientation
    params: {}
    weight: -5.0
  base_height_l2:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:base_height_l2
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - base
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      sensor_cfg:
        name: height_scanner_base
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      target_height: 0.33
    weight: -35.0
  body_lin_acc_l2: null
  joint_torques_l2:
    func: isaaclab.envs.mdp.rewards:joint_torques_l2
    params:
      asset_cfg:
        name: robot
        joint_names: .*
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: -2.5e-06
  joint_vel_l2: null
  joint_acc_l2:
    func: isaaclab.envs.mdp.rewards:joint_acc_l2
    params:
      asset_cfg:
        name: robot
        joint_names: .*
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: -5.0e-09
  joint_deviation_l1:
    func: isaaclab.envs.mdp.rewards:joint_deviation_l1
    params:
      asset_cfg:
        name: robot
        joint_names:
        - .*_hip_joint
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: -0.5
  joint_pos_limits: null
  joint_vel_limits: null
  joint_power:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.mdp.rewards:joint_power
    params:
      asset_cfg:
        name: robot
        joint_names: .*
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: -2.0e-05
  stand_still:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.mdp.rewards:stand_still
    params:
      command_name: base_velocity
      command_threshold: 0.05
      asset_cfg:
        name: robot
        joint_names:
        - FL_hip_joint
        - FL_thigh_joint
        - FL_shank_joint
        - FR_hip_joint
        - FR_thigh_joint
        - FR_shank_joint
        - RL_hip_joint
        - RL_thigh_joint
        - RL_shank_joint
        - RR_hip_joint
        - RR_thigh_joint
        - RR_shank_joint
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: -0.2
  joint_pos_penalty: null
  wheel_vel_penalty: null
  joint_mirror:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:joint_mirror
    params:
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: null
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      mirror_joints:
      - - FR_(thigh|shank).*
        - RL_(thigh|shank).*
      - - FL_(thigh|shank).*
        - RR_(thigh|shank).*
      stair_scale: 0.19999999999999998
    weight: -0.4
  action_mirror: null
  action_sync: null
  applied_torque_limits: null
  action_rate_l2:
    func: isaaclab.envs.mdp.rewards:action_rate_l2
    params: {}
    weight: -0.01
  undesired_contacts:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.mdp.rewards:undesired_contacts
    params:
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - ^(?!.*.*_FOOT).*
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      threshold: 1.0
    weight: -0.5
  contact_forces:
    func: isaaclab.envs.mdp.rewards:contact_forces
    params:
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      threshold: 100.0
    weight: -0.025
  track_lin_vel_xy_exp:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.mdp.rewards:track_lin_vel_xy_exp
    params:
      command_name: base_velocity
      std: 0.5
    weight: 1.5
  track_ang_vel_z_exp:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.mdp.rewards:track_ang_vel_z_exp
    params:
      command_name: base_velocity
      std: 0.5
    weight: 1.2
  feet_air_time:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:approach_and_flat_air_time
    params:
      command_name: base_velocity
      threshold: 0.1
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: 1.2
  feet_air_time_variance:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:feet_air_time_variance
    params:
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      stair_scale: 0.2
    weight: -4.0
  diagonal_footfall:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:StairDiagonalFootfallReward
    params:
      command_name: base_velocity
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - FL_FOOT
        - RR_FOOT
        - FR_FOOT
        - RL_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: true
      stair_scale: 0.2
    weight: 0.0
  feet_gait: null
  feet_contact: null
  feet_contact_without_cmd: null
  feet_stumble: null
  feet_slide:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.mdp.rewards:feet_slide
    params:
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
    weight: -0.15
  feet_height: null
  feet_height_body:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:feet_height_body
    params:
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      asset_cfg:
        name: robot
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names:
        - .*_FOOT
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      tanh_mult: 2.0
      target_height: -0.23
      command_name: base_velocity
    weight: -4.0
  feet_distance_y_exp: null
  upward: null
  stair_progress:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:stair_progress
    params:
      command_name: base_velocity
    weight: 0.35
  stair_platform_success:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:platform_success
    params: {}
    weight: 5.0
  stair_turn_success:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:turn_success
    params: {}
    weight: 5.0
  stair_bottom_success:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:bottom_success
    params: {}
    weight: 5.0
  stair_swing_time:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:stair_swing_time
    params:
      command_name: base_velocity
    weight: 0.8
  stair_foot_clearance:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:stair_foot_clearance
    params:
      command_name: base_velocity
      foot_spheres:
        FL_FOOT: !!python/tuple
        - -0.008
        - 0.0035
        - -0.02
        - 0.022
        FR_FOOT: !!python/tuple
        - -0.008
        - 0.0035
        - -0.02
        - 0.022
        RL_FOOT: !!python/tuple
        - -0.008
        - 0.0035
        - -0.02
        - 0.022
        RR_FOOT: !!python/tuple
        - -0.008
        - 0.0035
        - -0.02
        - 0.022
    weight: 0.9
  stair_high_platform_success:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:high_platform_success
    params: {}
    weight: 2.0
  stair_descent_foot_placement:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.rewards:DescentFootPlacementReward
    params:
      command_name: base_velocity
      min_step_height: 0.08
    weight: 0.4
terminations:
  time_out:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.terminations:moving_time_out
    params: {}
    time_out: true
  terrain_out_of_bounds: null
  illegal_contact:
    func: isaaclab.envs.mdp.terminations:illegal_contact
    params:
      sensor_cfg:
        name: contact_forces
        joint_names: null
        joint_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        fixed_tendon_names: null
        fixed_tendon_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        body_names: base
        body_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        object_collection_names: null
        object_collection_ids: !!python/object/apply:builtins.slice
        - null
        - null
        - null
        preserve_order: false
      threshold: 1.0
    time_out: false
  stair_route_failure:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.terminations:stair_route_failure
    params: {}
    time_out: false
  turn_complete:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.terminations:turn_complete
    params: {}
    time_out: true
  fallen:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.terminations:fallen
    params: {}
    time_out: false
  tile_exit:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.terminations:tile_exit
    params: {}
    time_out: true
  ascent_only_complete:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.terminations:ascent_only_complete
    params: {}
    time_out: true
curriculum:
  terrain_levels:
    func: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.curriculums:course_levels
    params: {}
  command_levels_lin_vel: null
  command_levels_ang_vel: null
commands:
  base_velocity:
    class_type: imgo2_rl.tasks.manager_based.locomotion.velocity.stairs.mdp.commands:StairVelocityCommand
    resampling_time_range: !!python/tuple
    - 8.0
    - 8.0
    debug_vis: false
    asset_name: robot
    heading_command: false
    heading_control_stiffness: 1.0
    rel_standing_envs: 0.1
    rel_heading_envs: 1.0
    ranges:
      lin_vel_x: !!python/tuple
      - -0.8
      - 0.8
      lin_vel_y: !!python/tuple
      - -0.4
      - 0.4
      ang_vel_z: !!python/tuple
      - -1.0
      - 1.0
      heading: null
    goal_vel_visualizer_cfg:
      prim_path: /Visuals/Command/velocity_goal
      markers:
        arrow:
          func: isaaclab.sim.spawners.from_files.from_files:spawn_from_usd
          visible: true
          semantic_tags: null
          copy_from_source: true
          mass_props: null
          deformable_props: null
          rigid_props: null
          collision_props: null
          activate_contact_sensors: false
          scale: !!python/tuple
          - 0.5
          - 0.5
          - 0.5
          articulation_props: null
          fixed_tendons_props: null
          spatial_tendons_props: null
          joint_drive_props: null
          visual_material_path: material
          visual_material:
            func: isaaclab.sim.spawners.materials.visual_materials:spawn_preview_surface
            diffuse_color: !!python/tuple
            - 0.0
            - 1.0
            - 0.0
            emissive_color: !!python/tuple
            - 0.0
            - 0.0
            - 0.0
            roughness: 0.5
            metallic: 0.0
            opacity: 1.0
          usd_path: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Props/UIElements/arrow_x.usd
          variants: null
    current_vel_visualizer_cfg:
      prim_path: /Visuals/Command/velocity_current
      markers:
        arrow:
          func: isaaclab.sim.spawners.from_files.from_files:spawn_from_usd
          visible: true
          semantic_tags: null
          copy_from_source: true
          mass_props: null
          deformable_props: null
          rigid_props: null
          collision_props: null
          activate_contact_sensors: false
          scale: !!python/tuple
          - 0.5
          - 0.5
          - 0.5
          articulation_props: null
          fixed_tendons_props: null
          spatial_tendons_props: null
          joint_drive_props: null
          visual_material_path: material
          visual_material:
            func: isaaclab.sim.spawners.materials.visual_materials:spawn_preview_surface
            diffuse_color: !!python/tuple
            - 0.0
            - 0.0
            - 1.0
            emissive_color: !!python/tuple
            - 0.0
            - 0.0
            - 0.0
            roughness: 0.5
            metallic: 0.0
            opacity: 1.0
          usd_path: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Props/UIElements/arrow_x.usd
          variants: null
    stair_speed_range: !!python/tuple
    - 0.15
    - 0.4
    steps_per_iteration: 24
    speed_iteration_offset: 0
    speed_origin_iteration: 0
    speed_stages: !!python/tuple
    - !!python/tuple
      - 0
      - -0.5
      - 0.5
      - 0.4
      - 1.0
      - 0.35
      - 0.5
    - !!python/tuple
      - 5000
      - -1.0
      - 1.0
      - 0.6
      - 1.5
      - 0.5
      - 0.75
    - !!python/tuple
      - 7000
      - -1.5
      - 1.5
      - 0.8
      - 2.0
      - 0.75
      - 1.0
    - !!python/tuple
      - 10000
      - -2.0
      - 2.0
      - 1.0
      - 3.0
      - 1.0
      - 1.5
    stair_heading_gain: 1.0
    stair_heading_offset: 0.08
    stair_stop_probability: 0.25
    stair_stop_duration: !!python/tuple
    - 1.0
    - 2.0
base_link_name: base
foot_link_name: .*_FOOT
joint_names:
- FL_hip_joint
- FL_thigh_joint
- FL_shank_joint
- FR_hip_joint
- FR_thigh_joint
- FR_shank_joint
- RL_hip_joint
- RL_thigh_joint
- RL_shank_joint
- RR_hip_joint
- RR_thigh_joint
- RR_shank_joint
stairs_enable_curriculum: true
stairs_success_hold_s: 0.3
stair_course_keep_high_stairs: false
stair_reverse_descent_probability: 0.5
stair_turn_probability: 0.3
stair_curriculum_batch: 20

```

</details>
