"""Stair layout and cross-experiment checkpoint checks; standard library only."""

import ast
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[2]
STAIRS = ROOT / "imgo2_rl/source/imgo2_rl/imgo2_rl/tasks/manager_based/locomotion/velocity/stairs"
spec = importlib.util.spec_from_file_location("_stairs_geometry_test", STAIRS / "geometry.py")
geometry = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = geometry
spec.loader.exec_module(geometry)


def config():
    return NS(num_rows=10, num_cols=15, size=(16., 16.), flat_fraction=.4,
              step_counts=geometry.DEFAULT_STEP_COUNTS, step_heights=geometry.DEFAULT_STEP_HEIGHTS,
              tread_depths=(.30, .35, .40), stair_width=2.4, approach_length=2.,
              spawn_x=1., min_platform_length=2., min_landing_length=2.,
              top_start_columns=3, ascent_only_columns=3)


class StairGeometryTests(unittest.TestCase):
    def test_default_grid_preserves_flat_and_exact_final_height(self):
        cfg = config()
        geometry.validate_layout(cfg)
        self.assertEqual(geometry.flat_columns(cfg), 6)
        self.assertFalse(geometry.cell_spec(cfg, 9, 0).is_stairs)
        spec = geometry.cell_spec(cfg, 9, 9)
        self.assertTrue(spec.is_stairs)
        self.assertEqual(spec.count, 12)
        self.assertEqual(spec.height, .18)
        self.assertAlmostEqual(spec.top_height, 2.16)

    def test_each_tread_depth_occurs_for_each_route(self):
        cfg = config()
        columns = [geometry.cell_spec(cfg, 9, column) for column in range(cfg.num_cols)]
        routes = (
            [spec for spec in columns if spec.ascent_only],
            [spec for spec in columns if spec.is_stairs and not spec.ascent_only and not spec.starts_on_top],
            [spec for spec in columns if spec.starts_on_top],
        )
        for route in routes:
            self.assertEqual([spec.depth for spec in route], list(cfg.tread_depths))

    def test_flat_origin_and_stair_origin_match_their_ground(self):
        cfg = config()
        self.assertEqual(geometry.cell_spec(cfg, 0, 0).origin, (8., 8., 0.))
        self.assertEqual(geometry.cell_spec(cfg, 0, 6).origin, (1., 8., 0.))
        self.assertEqual(len(geometry.pyramid_boxes(geometry.cell_spec(cfg, 0, 0), 2.)), 1)

    def test_invalid_layouts_fail_early(self):
        for field, value in (("size", (4., 4.)), ("num_rows", 9), ("flat_fraction", 0.),
                             ("spawn_x", 2.), ("stair_width", 17.), ("tread_depths", (0.,)),
                             ("size", (float("nan"), 4.)), ("min_platform_length", -.5)):
            cfg = config()
            setattr(cfg, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                geometry.validate_layout(cfg)

    def test_replacement_rewards_preserve_manager_parameter_contracts(self):
        common = ast.parse((STAIRS.parent / "velocity_env_cfg.py").read_text(encoding="utf-8-sig"))
        rewards = next(n for n in common.body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg")
        params = {}
        for node in rewards.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                keyword = next((k for k in node.value.keywords if k.arg == "params"), None)
                params[node.targets[0].id] = set(ast.literal_eval(k) for k in keyword.value.keys) if keyword else set()
        reward_source = ast.parse((STAIRS / "mdp/rewards.py").read_text()).body
        functions = {n.name: n for n in reward_source if isinstance(n, ast.FunctionDef)}
        classes = {n.name: n for n in reward_source if isinstance(n, ast.ClassDef)}
        config_tree = ast.parse((STAIRS / "stairs_env_cfg.py").read_text())
        checked = 0
        for node in ast.walk(config_tree):
            if not isinstance(node, ast.Assign):
                continue
            name = ast.unparse(node.targets[0])
            if name.startswith("self.rewards.") and name.endswith(".func"):
                reward_name = name.split(".")[2]
                if node.value.attr in classes:
                    fn = next(method for method in classes[node.value.attr].body
                              if isinstance(method, ast.FunctionDef) and method.name == "__call__")
                    arguments = [arg.arg for arg in fn.args.args][2:]
                else:
                    fn = functions[node.value.attr]
                    arguments = [arg.arg for arg in fn.args.args][1:]
                added_params = {
                    target.slice.value
                    for assignment in ast.walk(config_tree) if isinstance(assignment, ast.Assign)
                    for target in assignment.targets
                    if isinstance(target, ast.Subscript)
                    and ast.unparse(target.value) == f"self.rewards.{reward_name}.params"
                }
                defaults = set(arguments[len(arguments) - len(fn.args.defaults):]) if fn.args.defaults else set()
                self.assertEqual(set(arguments), params[reward_name] | added_params | defaults, reward_name)
                checked += 1
        self.assertEqual(checked, 5)
        for reward_name in ("lin_vel_z_l2", "ang_vel_xy_l2", "joint_mirror", "feet_air_time_variance"):
            args = {arg.arg for arg in functions[reward_name].args.args[1:]}
            self.assertEqual(args, params[reward_name] | {"stair_scale"})


class CheckpointSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "imgo2_rl/scripts/rl_lab/ppo/train.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        cls.branch = next(n for n in main.body if isinstance(n, ast.If)
                          and any(isinstance(a, ast.Name) and a.id == "resume_path" and isinstance(a.ctx, ast.Store)
                                  for a in ast.walk(n)))

    def resolve(self, checkpoint):
        scope = {"os": os, "args_cli": NS(checkpoint=checkpoint),
                 "agent_cfg": NS(resume=True, algorithm=NS(class_name="PPO"), load_run="old", load_checkpoint=checkpoint),
                 "log_root_path": "/new/stairs/experiment",
                 "get_checkpoint_path": lambda *args: "/legacy/regex/result.pt"}
        exec(compile(ast.Module(body=[self.branch], type_ignores=[]), "<actual checkpoint selection>", "exec"), scope)
        return scope["resume_path"]

    def test_explicit_checkpoint_can_belong_to_another_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            path.write_bytes(b"checkpoint selection only")
            self.assertEqual(self.resolve(str(path)), str(path.resolve()))

    def test_regex_keeps_legacy_lookup(self):
        self.assertEqual(self.resolve("model_.*.pt"), "/legacy/regex/result.pt")

    def test_missing_explicit_path_fails_clearly(self):
        with self.assertRaises(FileNotFoundError):
            self.resolve("/tmp/nonexistent_imgo2_stair_checkpoint.pt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
