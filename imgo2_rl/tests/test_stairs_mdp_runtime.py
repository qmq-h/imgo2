"""Execute real stair tensor logic against a mock scene, without Isaac or PhysX.

Requires torch. Physics/scene spawning and the real observation manager are not tested here.
"""

import ast
import importlib.util
import sys
import types
from types import SimpleNamespace as NS
import unittest

import torch

from test_stairs_geometry import STAIRS, config

PACKAGE = "_imgo2_stairs_tensor_test.stairs"
for name, path in ((PACKAGE.rsplit(".", 1)[0], STAIRS.parent), (PACKAGE, STAIRS), (PACKAGE + ".mdp", STAIRS / "mdp")):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[module.__name__] = module


def load(relative):
    name = PACKAGE + "." + relative.replace("/", ".")
    spec = importlib.util.spec_from_file_location(name, STAIRS / (relative + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


geometry = load("geometry")
state_module = load("mdp/state")
terms = load("mdp/terminations")
curriculum = load("mdp/curriculums")


def extracted_functions(filename, names, scope):
    tree = ast.parse((STAIRS / "mdp" / filename).read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(filename), "exec"), scope)
    return scope


class Robot:
    def __init__(self, count):
        self.data = NS(heading_w=torch.zeros(count), root_pos_w=torch.zeros(count, 3),
                       body_pos_w=torch.zeros(count, 4, 3),
                       projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(count, 1))

    def find_bodies(self, pattern):
        return [0, 1, 2, 3], ["FL_FOOT", "FR_FOOT", "RL_FOOT", "RR_FOOT"]


class Scene(dict):
    pass


def environment(level=0, columns=(0, 7, 13)):
    cfg = config()
    table = torch.tensor([[geometry.cell_spec(cfg, row, col).origin
                           for col in range(cfg.num_cols)] for row in range(cfg.num_rows)])
    origins = table[level, list(columns)].clone()
    terrain = NS(cfg=NS(terrain_generator=cfg), terrain_levels=torch.full((3,), level, dtype=torch.long),
                 terrain_types=torch.tensor(columns), max_terrain_level=cfg.num_rows, terrain_origins=table,
                 env_origins=origins)
    robot = Robot(3)
    robot.data.root_pos_w = origins + torch.tensor([0., 0., .35])
    contacts = NS(data=NS(net_forces_w=torch.tensor([[[0., 0., 20.]] * 4] * 3)),
                  find_bodies=lambda names, preserve_order=False: ([0, 1, 2, 3], names))
    scene = Scene(robot=robot, contact_forces=contacts)
    scene.terrain, scene.env_origins = terrain, origins
    env = NS(scene=scene, cfg=NS(scene=NS(terrain=terrain.cfg), stairs_success_hold_s=.06,
                                  stair_turn_probability=.3, stair_curriculum_batch=1, stair_reverse_descent_probability=.5, stairs_enable_curriculum=True, stair_course_keep_high_stairs=False),
             num_envs=3, device="cpu", step_dt=.02, common_step_counter=0,
             termination_manager=NS(terminated=torch.zeros(3, dtype=torch.bool)),
             command_manager=NS(get_command=lambda _: torch.tensor([[.3, 0., 0.]] * 3)))
    state = state_module.task_state(env)
    state.reset(torch.arange(3), robot.data.root_pos_w)
    return env, state


def place_on_summit(env, state, env_id=1):
    data = state.geometry[env_id]
    origin = env.scene.env_origins[env_id]
    root = torch.tensor([data[5] + .8, 0., data[6] + .30])
    env.scene["robot"].data.root_pos_w[env_id] = root + origin
    for foot in range(4):
        env.scene["robot"].data.body_pos_w[env_id, foot] = origin + torch.tensor(
            [data[5] + .5 + .1 * foot, .15 * (-1) ** foot, data[6] + .04],
        )


class StairStateTests(unittest.TestCase):
    def test_signed_progress_and_once_per_step_update(self):
        env, state = environment()
        env.scene["robot"].data.root_pos_w[1, 0] += .01
        env.common_step_counter = 1
        state.update()
        self.assertAlmostEqual(float(state.delta_x[1]), .01, places=6)
        state.update()
        self.assertAlmostEqual(float(state.delta_x[1]), .01, places=6)
        env.scene["robot"].data.root_pos_w[1, 0] -= .02
        env.common_step_counter = 2
        state.update()
        self.assertAlmostEqual(float(state.delta_x[1]), -.02, places=6)

    def test_ground_height_matches_mesh_definition(self):
        env, state = environment()
        edge, depth = state.geometry[1, [4, 3]].tolist()
        xy = torch.tensor([[[edge + .10, 0.], [edge + depth + .10, 0.], [edge + .10, 7.5]]] * 3)
        height = state.height_at(xy)
        torch.testing.assert_close(height[0], torch.zeros(3))
        torch.testing.assert_close(height[1], torch.tensor([.04, .08, 0.]))

    def test_success_requires_four_feet_hold_and_fires_only_once(self):
        env, state = environment()
        place_on_summit(env, state)
        for step in range(1, 4):
            env.common_step_counter = step
            state.update()
        self.assertTrue(state.success[1])
        self.assertTrue(state.success_event[1])
        env.common_step_counter = 4
        state.update()
        self.assertFalse(state.success_event[1])
        self.assertTrue(state.success[1])
        self.assertFalse(state.success[0])
        env.cfg.stairs_success_hold_s = 0.
        env.common_step_counter = 5
        state.update()
        self.assertFalse(state.success[0])

    def test_front_feet_only_and_airborne_jump_do_not_succeed(self):
        env, state = environment()
        place_on_summit(env, state)
        env.scene["robot"].data.body_pos_w[1, 3, 0] = env.scene.env_origins[1, 0]
        for step in range(1, 6):
            env.common_step_counter = step
            state.update()
        self.assertFalse(state.success[1])
        place_on_summit(env, state)
        env.scene["contact_forces"].data.net_forces_w[1] = 0.
        for step in range(6, 11):
            env.common_step_counter = step
            state.update()
        self.assertFalse(state.success[1])

    def test_per_env_reset_does_not_erase_other_envs(self):
        env, state = environment()
        state.success[:] = True
        state.reset(torch.tensor([1]), env.scene["robot"].data.root_pos_w[1:2])
        self.assertEqual(state.success.tolist(), [True, False, True])
        self.assertEqual(float(state.delta_x[1]), 0.)

    def test_route_failure_and_successful_exit_are_distinct(self):
        env, state = environment()
        env.scene["robot"].data.root_pos_w[1, 1] += 1.2
        env.common_step_counter = 1
        self.assertTrue(terms.stair_route_failure(env)[1])
        state.success[2] = True
        env.scene["robot"].data.root_pos_w[2, 0] = env.scene.env_origins[2, 0] + state.geometry[2, 8] + .1
        env.common_step_counter = 2
        self.assertTrue(terms.tile_exit(env)[2])
        self.assertFalse(terms.stair_route_failure(env)[2])

    def test_curriculum_success_up_failure_down_and_no_initial_demotion(self):
        env, state = environment()
        env.scene.terrain.terrain_levels[1:] = 3
        curriculum.course_levels(env, torch.arange(3))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 3, 3])
        env.common_step_counter = 1
        state.success[1] = True
        curriculum.course_levels(env, torch.arange(3))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 4, 2])

    def test_curriculum_retains_final_level_and_does_not_promote_after_fall(self):
        env, state = environment()
        env.common_step_counter = 1
        env.scene.terrain.terrain_levels[1:] = 9
        state.success[1:] = True
        env.termination_manager.terminated[2] = True
        curriculum.course_levels(env, torch.arange(3))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 9, 8])

    def test_success_reward_is_not_reduced_by_dt(self):
        env, state = environment()
        state.last_step = env.common_step_counter
        state.platform_event[1] = True
        functions = extracted_functions("rewards.py", {"platform_success"}, {"task_state": state_module.task_state})
        reward = functions["platform_success"](env) * 5. * env.step_dt
        torch.testing.assert_close(reward, torch.tensor([0., 5., 0.]))

    def test_success_on_failure_is_not_paid(self):
        env, state = environment()
        state.last_step = env.common_step_counter
        state.platform_event[1] = True
        env.termination_manager.terminated[1] = True
        functions = extracted_functions("rewards.py", {"platform_success"}, {"task_state": state_module.task_state})
        self.assertEqual(float(functions["platform_success"](env)[1]), 0.)

    def test_returning_over_old_ground_cannot_farm_progress(self):
        env, state = environment()
        functions = extracted_functions("rewards.py", {"stair_progress"}, {"task_state": state_module.task_state})
        progress = functions["stair_progress"]
        env.scene["robot"].data.root_pos_w[1, 0] += .01
        env.common_step_counter = 1
        self.assertGreater(float(progress(env, "base_velocity")[1]), 0.)
        env.scene["robot"].data.root_pos_w[1, 0] -= .01
        env.common_step_counter = 2
        self.assertLess(float(progress(env, "base_velocity")[1]), 0.)
        env.scene["robot"].data.root_pos_w[1, 0] += .01
        env.common_step_counter = 3
        self.assertEqual(float(progress(env, "base_velocity")[1]), 0.)

    def test_stair_commands_keep_low_speed_and_flat_commands(self):
        env, state = environment()

        class BaseCommand:
            def __init__(self, cfg, env):
                self.cfg, self._env, self.device = cfg, env, env.device

            def _resample_command(self, ids):
                self.vel_command_b[ids] = torch.tensor([2., 1., .3] if self.cfg.speed_stages else [.1, .2, .3])
                self.is_standing_env[ids] = True

            def _update_command(self):
                self.vel_command_b[self.is_standing_env] = 0.

        tree = ast.parse((STAIRS / "mdp/commands.py").read_text())
        command_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StairVelocityCommand")
        scope = {"torch": torch, "UniformVelocityCommand": BaseCommand,
                 "task_state": state_module.task_state,
                 "wrap_to_pi": lambda angle: torch.atan2(torch.sin(angle), torch.cos(angle))}
        exec(compile(ast.Module(body=[command_class], type_ignores=[]), "<actual command class>", "exec"), scope)
        cfg = NS(speed_stages=(), steps_per_iteration=24, speed_iteration_offset=0, stair_speed_range=(.15, .15), stair_heading_gain=1., stair_heading_offset=0.,
                 stair_stop_probability=0., stair_stop_duration=(1., 2.))
        command = scope["StairVelocityCommand"](cfg, env)
        command.time_left = torch.ones(3)
        command.vel_command_b = torch.zeros(3, 3)
        command.is_standing_env = torch.zeros(3, dtype=torch.bool)
        command.robot = NS(data=NS(heading_w=torch.tensor([0., .2, -.2])))
        command._resample_command(torch.arange(3))
        torch.testing.assert_close(command.vel_command_b[0], torch.tensor([.1, .2, .3]))
        torch.testing.assert_close(command.vel_command_b[1:, 0], torch.tensor([.15, .15]))
        self.assertEqual(command.is_standing_env.tolist(), [True, False, False])
        command._update_command()
        torch.testing.assert_close(command.vel_command_b[1:, 2], torch.tensor([-.2, .2]))

        state.reverse_descent[2] = True
        command.robot.data.heading_w[2] = -torch.pi + .2
        cfg.stair_stop_probability = 1.
        command._resample_command(torch.tensor([2]))
        command._update_command()
        torch.testing.assert_close(command.vel_command_b[2], torch.zeros(3))
        self.assertTrue(1. <= command.time_left[2] <= 2.)
        command._resample_command(torch.tensor([2]))
        command._update_command()
        torch.testing.assert_close(command.vel_command_b[2], torch.tensor([-.15, 0., -.2]))

        # 转圈覆盖正 X 纠偏以及站立，平地范围按实际 rollout 长度解锁。
        cfg.ranges = NS()
        cfg_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StairVelocityCommandCfg")
        cfg.speed_stages = ast.literal_eval(next(n.value for n in cfg_class.body
                                                if isinstance(n, ast.AnnAssign) and n.target.id == "speed_stages"))
        for iteration, limit in ((4999, .5), (5000, 1.), (6999, 1.), (7000, 1.5), (9999, 1.5), (10000, 2.)):
            env.common_step_counter = 24 * iteration
            command._resample_command(torch.arange(3))
            self.assertEqual(cfg.ranges.lin_vel_x, (-limit, limit))
            xy = command.vel_command_b[0, :2]
            self.assertAlmostEqual(float(torch.linalg.vector_norm(xy)), limit, places=5)
            self.assertAlmostEqual(float(xy[0] / xy[1]), 2.)
        state.turn_goal[1] = -torch.pi
        state.turn_active[1] = True
        command._update_command()
        torch.testing.assert_close(command.vel_command_b[1], torch.tensor([0., 0., -1.5]))

    def test_turn_completes_on_tread_in_both_directions_and_resets(self):
        for direction, goal in ((1, torch.pi), (-1, 2 * torch.pi)):
            env, state = environment()
            footstep = state.geometry[1, 4] + .15
            origin = env.scene.env_origins[1, 0]
            robot = env.scene["robot"]
            robot.data.root_pos_w[1, 0] = origin + footstep
            state.turn_episode[1] = True
            state.turn_trigger_x[1] = footstep - .01
            state.turn_goal[1] = direction * goal
            for angle in torch.linspace(0., goal + .02, 12):
                robot.data.heading_w[1] = torch.atan2(torch.sin(direction * angle), torch.cos(direction * angle))
                env.common_step_counter += 1
                state.update()
            self.assertTrue(terms.turn_complete(env)[1])
            self.assertFalse(state.platform_reached[1])
            robot.data.root_pos_w[1, 1] += .32
            env.common_step_counter += 1
            self.assertTrue(terms.stair_route_failure(env)[1])
            self.assertFalse(terms.turn_complete(env)[1])
            state.reset(torch.tensor([1]), robot.data.root_pos_w[1:2])
            self.assertFalse(state.turn_active[1])

    def test_level_requires_group_results_and_excludes_turns(self):
        env, state = environment()
        env.common_step_counter = 1
        env.cfg.stair_curriculum_batch = 20
        state.success[1] = True
        state.turn_episode[1] = True
        curriculum.course_levels(env, [1])
        self.assertFalse(state.course_attempts.any())
        state.turn_episode[1] = False
        for _ in range(19):
            curriculum.course_levels(env, [1])
        self.assertEqual(int(env.scene.terrain.terrain_levels[1]), 0)
        curriculum.course_levels(env, [1])
        self.assertEqual(int(env.scene.terrain.terrain_levels[1]), 1)

    def test_stair_stop_excludes_only_commanded_idle_steps_from_timeout(self):
        env, state = environment()
        env.episode_length_buf = torch.tensor([100, 100, 100])
        env.max_episode_length = 100
        env.command_manager.get_command = lambda _: torch.tensor([[0., 0., 0.], [0., 0., 0.], [-.3, 0., 0.]])
        self.assertEqual(terms.moving_time_out(env).tolist(), [True, False, True])
        self.assertEqual(terms.moving_time_out(env).tolist(), [True, False, True])
        self.assertEqual(state.paused_steps.tolist(), [0, 1, 0])
        state.reset(torch.tensor([1]), env.scene["robot"].data.root_pos_w[1:2])
        self.assertEqual(int(state.paused_steps[1]), 0)

    def test_actual_generator_preserves_mesh_and_origin_grid(self):
        import numpy as np
        import trimesh
        tree = ast.parse((STAIRS / "terrain.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StairTerrainGenerator")
        scope = {"np": np, "trimesh": trimesh, "validate_layout": geometry.validate_layout,
                 "cell_spec": geometry.cell_spec, "pyramid_boxes": geometry.pyramid_boxes}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<actual terrain generator>", "exec"), scope)
        terrain = scope["StairTerrainGenerator"](config())
        self.assertEqual(terrain.terrain_origins.shape, (10, 15, 3))
        np.testing.assert_allclose(terrain.terrain_origins[0, 0], [8., 8., 0.])
        np.testing.assert_allclose(terrain.terrain_origins[0, 6], [1., 104., 0.])
        np.testing.assert_allclose(terrain.terrain_mesh.bounds[1], [160., 240., 2.16])
        self.assertTrue(terrain.terrain_mesh.is_watertight)

    def test_single_env_importer_selects_stairs(self):
        class Importer:
            def configure_env_origins(self, origins):
                self.terrain_origins = origins
                self.terrain_levels = torch.zeros(self.cfg.num_envs, dtype=torch.long)
                self.terrain_types = torch.zeros_like(self.terrain_levels)
                self.env_origins = origins[self.terrain_levels, self.terrain_types].clone()

        tree = ast.parse((STAIRS / "terrain.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StairTerrainImporter")
        scope = {"TerrainImporter": Importer, "flat_columns": geometry.flat_columns}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<actual importer>", "exec"), scope)
        importer = scope["StairTerrainImporter"]()
        cfg = config()
        importer.cfg = NS(num_envs=1, terrain_generator=cfg)
        origins = torch.tensor([[geometry.cell_spec(cfg, row, col).origin
                                 for col in range(cfg.num_cols)] for row in range(cfg.num_rows)])
        importer.configure_env_origins(origins)
        self.assertEqual(importer.terrain_types.tolist(), [6])
        torch.testing.assert_close(importer.env_origins[0], torch.tensor([1., 8., 0.]))

    def test_gym_registration_points_to_existing_config_classes(self):
        import gymnasium as gym
        package_name = "imgo2_rl.tasks.manager_based.locomotion.velocity.stairs"
        task = "Imgo2-stair-course-ppo"
        previous = gym.registry.get(task)
        try:
            exec(compile((STAIRS / "__init__.py").read_text(), "<stairs package registration>", "exec"),
                 {"__name__": package_name})
            config_tree = ast.parse((STAIRS / "stairs_env_cfg.py").read_text())
            class_names = {n.name for n in config_tree.body if isinstance(n, ast.ClassDef)}
            registered = [item.id for item in gym.registry.values()
                          if str(item.kwargs.get("env_cfg_entry_point", "")).startswith(package_name + ".")]
            self.assertEqual(registered, [task])
            self.assertFalse((STAIRS.parent / "stair_course").exists())
            spec = gym.spec(task)
            self.assertEqual(spec.entry_point, "isaaclab.envs:ManagerBasedRLEnv")
            module, name = spec.kwargs["env_cfg_entry_point"].split(":")
            self.assertEqual(module, package_name + ".stairs_env_cfg")
            self.assertIn(name, class_names)
        finally:
            if previous is None:
                gym.registry.pop(task, None)
            else:
                gym.registry[task] = previous


if __name__ == "__main__":
    unittest.main(verbosity=2)
