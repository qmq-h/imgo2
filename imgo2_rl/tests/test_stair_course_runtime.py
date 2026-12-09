"""Check the course mesh, milestone payouts and per-role curriculum on CPU."""

import ast
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_stairs_mdp_runtime import PACKAGE, STAIRS, curriculum, environment, geometry, load, terms


class MockManagerTermBase:
    def __init__(self, cfg, env):
        pass


def load_diagonal_footfall():
    path = STAIRS.parent / "mdp" / "rewards.py"
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DiagonalFootfallReward")
    scope = dict(ManagerTermBase=MockManagerTermBase, RewTerm=object, ManagerBasedRLEnv=object,
                 SceneEntityCfg=object, torch=torch)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[node.name]


with patch.dict(sys.modules, {
    "isaaclab.managers": NS(ManagerTermBase=MockManagerTermBase, SceneEntityCfg=lambda *args, **kwargs: None),
    "isaaclab.utils.math": NS(quat_apply=lambda quat, vec: vec, quat_from_euler_xyz=None),
    f"{PACKAGE.rsplit('.', 1)[0]}.mdp": NS(
        feet_air_time=lambda *args: torch.ones(3),
        DiagonalFootfallReward=load_diagonal_footfall(),
    ),
}):
    rewards = load("mdp/rewards")
    events = load("mdp/events")


def course_environment(columns=(0, 10, 13), level=9):
    env, state = environment(level=level, columns=columns)
    env.cfg.stairs_success_hold_s = .30
    return env, state


def place(env, idx, x, ground):
    origin = env.scene.env_origins[idx]
    robot = env.scene["robot"]
    robot.data.root_pos_w[idx] = origin + torch.tensor([x, 0., ground + .33])
    robot.data.body_pos_w[idx] = origin + torch.tensor([
        [x + dx, y, ground + .04] for dx, y in ((.23, .15), (.23, -.15), (-.23, .15), (-.23, -.15))
    ])


def advance(env, state, steps):
    for _ in range(steps):
        env.common_step_counter += 1
        state.update()


class StairCourseTests(unittest.TestCase):
    def test_pyramid_height_matches_collision_boxes_across_the_square(self):
        for level in range(10):
            for raised_column, recessed_column in zip((6, 7, 8), (12, 13, 14), strict=True):
                columns = (0, raised_column, recessed_column)
                env, state = course_environment(columns=columns, level=level)
                cfg = env.scene.terrain.cfg.terrain_generator
                geometry.validate_layout(cfg)
                depth = float(state.geometry[1, 3])
                count = cfg.step_counts[level]
                radii = [.51, *(1. + (i + .5) * depth for i in range(count))]
                offsets = [(r, 0.) for r in radii] + [(0., -r) for r in radii] + [(-r, r) for r in radii]
                points = torch.tensor([
                    [(float(state.geometry[i, geometry.PYRAMID_CENTER_X]) + x, y) for x, y in offsets]
                    for i in range(3)
                ])
                actual = state.height_at(points)
                for index, column in enumerate(columns):
                    spec = geometry.cell_spec(cfg, level, column)
                    pieces = geometry.pyramid_boxes(spec, cfg.min_platform_length)
                    expected = []
                    for x, y in points[index].tolist():
                        tile_x, tile_y = x + spec.origin[0], y + spec.origin[1]
                        tops = [
                            center[2] + dimensions[2] / 2.
                            for dimensions, center in pieces
                            if abs(tile_x - center[0]) <= dimensions[0] / 2.
                            and abs(tile_y - center[1]) <= dimensions[1] / 2.
                        ]
                        expected.append(max(tops, default=0.))
                    torch.testing.assert_close(actual[index], torch.tensor(expected))

    def test_pyramid_course_and_recessed_descent_keep_distinct_success_paths(self):
        env, state = course_environment()
        data = state.geometry
        raised_center = float(data[1, geometry.PYRAMID_CENTER_X])
        recessed_center = float(data[2, geometry.PYRAMID_CENTER_X])
        place(env, 1, raised_center, float(data[1, 6]))
        place(env, 2, float(data[2, geometry.PLATFORM_END]) - 1., float(data[2, 6]))
        advance(env, state, 15)
        self.assertEqual(state.platform_reached.tolist(), [False, True, False])
        self.assertFalse(state.success.any())

        place(env, 1, float(data[1, geometry.BOTTOM_START]) + .45, 0.)
        place(env, 2, recessed_center, 0.)
        advance(env, state, 15)
        self.assertEqual(state.success.tolist(), [False, True, True])
        self.assertFalse(terms.fallen(env).any())
        place(env, 2, recessed_center + .85, 0.)
        advance(env, state, 1)
        self.assertTrue(terms.tile_exit(env)[2])
        self.assertFalse(terms.stair_route_failure(env)[2])

    def test_pyramid_reset_spawns_on_matching_surface_before_descent(self):
        env, state = course_environment()
        robot = env.scene["robot"]
        robot.data.default_root_state = torch.zeros((3, 13))
        robot.data.default_root_state[:, 2] = .35
        robot.write_root_pose_to_sim = lambda poses, env_ids: robot.data.root_pos_w.index_copy_(
            0, env_ids, poses[:, :3]
        )
        robot.write_root_velocity_to_sim = lambda *_args, **_kwargs: None
        with patch.object(events, "quat_from_euler_xyz", return_value=torch.tensor([[1., 0., 0., 0.]] * 3)):
            events.reset_course_root(env, torch.arange(3), NS(name="robot"))
        local = robot.data.root_pos_w - env.scene.env_origins
        torch.testing.assert_close(local[:, 2] - state.height_at(local[:, :2]), torch.full((3,), .35))
        self.assertLess(float(local[1, 0]), float(state.geometry[1, 4]))
        self.assertLess(float(local[2, 0]), float(state.geometry[2, geometry.PLATFORM_END]))

    def test_convex_route_has_twelve_rises_two_meter_platform_and_twelve_drops(self):
        env, state = course_environment()
        cfg = env.scene.terrain.cfg.terrain_generator
        geometry.validate_layout(cfg)
        spec = geometry.cell_spec(cfg, 9, 10)
        self.assertEqual(spec.count, 12)
        pieces = geometry.pyramid_boxes(spec, cfg.min_platform_length)
        self.assertEqual(pieces[-1][0][:2], (2., 2.))
        first = float(state.geometry[1, 4])
        top_end = float(state.geometry[1, geometry.PLATFORM_END])
        center = float(state.geometry[1, geometry.PYRAMID_CENTER_X])
        coordinates = [
            0.,
            *(first + (i + .5) * spec.depth for i in range(spec.count - 1)),
            center,
            *(top_end + (i + .5) * spec.depth for i in range(spec.count - 1)),
            float(state.geometry[1, geometry.BOTTOM_START]) + .1,
        ]
        xy = torch.tensor([[(x, 0.) for x in coordinates]] * 3)
        steps = [0, *range(1, 13), *range(11, 0, -1), 0]
        torch.testing.assert_close(state.height_at(xy)[1], torch.tensor(steps) * .18)

    def test_platform_and_bottom_pay_once_after_stable_hold(self):
        env, state = course_environment()
        x = float(state.geometry[1, 5]) + .7
        place(env, 1, x, 2.16)
        place(env, 2, x, 2.16)
        advance(env, state, 14)
        self.assertFalse(state.platform_reached.any())
        advance(env, state, 1)
        torch.testing.assert_close(5. * env.step_dt * rewards.platform_success(env), torch.tensor([0., 5., 0.]))
        self.assertFalse(state.success.any())
        advance(env, state, 1)
        self.assertFalse(rewards.platform_success(env).any())
        for idx in (1, 2):
            place(env, idx, float(state.geometry[idx, geometry.BOTTOM_START]) + .5, 0.)
        advance(env, state, 14)
        self.assertFalse(state.success.any())
        advance(env, state, 1)
        torch.testing.assert_close(5. * env.step_dt * rewards.bottom_success(env), torch.tensor([0., 5., 5.]))
        advance(env, state, 1)
        self.assertFalse(rewards.bottom_success(env).any())

    def test_course_cannot_finish_without_summit_and_rewards_exclude_true_failure(self):
        env, state = course_environment()
        for idx in (1, 2):
            place(env, idx, float(state.geometry[idx, geometry.BOTTOM_START]) + .5, 0.)
        advance(env, state, 15)
        self.assertEqual(state.success.tolist(), [False, False, True])
        env.termination_manager.terminated[2] = True
        self.assertFalse(rewards.bottom_success(env).any())
        state.reset(torch.tensor([2]), env.scene["robot"].data.root_pos_w[2:3])
        self.assertFalse(state.success.any())
        self.assertFalse(state.left_platform.any())

    def test_ascent_only_promotes_at_summit_and_does_not_pay_for_descent(self):
        env, state = course_environment(columns=(7, 10, 13), level=8)
        cfg = env.scene.terrain.cfg.terrain_generator
        columns = [geometry.pyramid_metadata(cfg, 8, column) for column in range(cfg.num_cols)]
        self.assertEqual(sum(row[geometry.ASCENT_ONLY] for row in columns), 3)
        self.assertEqual(sum(row[geometry.START_ON_TOP] for row in columns), 3)
        self.assertEqual(
            [row[3] for row in columns if row[geometry.ASCENT_ONLY]],
            [.30, .35, .40],
        )
        for idx in range(3):
            data = state.geometry[idx]
            place(env, idx, float(data[5]) + .7, float(data[6]))
        advance(env, state, 15)

        self.assertEqual(terms.ascent_only_complete(env).tolist(), [True, False, False])
        torch.testing.assert_close(5. * env.step_dt * rewards.platform_success(env), torch.tensor([5., 5., 0.]))
        self.assertFalse(rewards.bottom_success(env).any())
        statistics = curriculum.course_levels(env, torch.arange(3))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [9, 7, 7])
        self.assertEqual(statistics["ascent_success_rate"], 1.)
        self.assertEqual(statistics["course_success_rate"], 0.)
        self.assertEqual(statistics["descent_success_rate"], 0.)

    def test_descending_height_keeps_normal_body_clearance(self):
        env, state = course_environment()
        x = float(state.geometry[1, geometry.PLATFORM_END]) + .55
        place(env, 1, x, 1.80)
        advance(env, state, 1)
        self.assertFalse(terms.fallen(env)[1])
        env.scene["robot"].data.root_pos_w[1, 2] = 1.86
        advance(env, state, 1)
        self.assertTrue(terms.fallen(env)[1])

    def test_high_stair_resets_keep_only_selected_roles_on_high_rows(self):
        env, state = course_environment(columns=(7, 10, 13), level=6)
        terrain = env.scene.terrain
        events._assign_fixed_high_stairs(env, torch.arange(3), state.geometry)
        self.assertEqual(terrain.terrain_levels.tolist(), [9, 6, 8])
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        torch.testing.assert_close(env.scene.env_origins, origins)

    def test_high_summit_bonus_uses_original_once_only_success_event(self):
        env, state = course_environment(columns=(7, 10, 13), level=8)
        env.scene.terrain.terrain_levels[1] = 7
        for idx in range(3):
            data = state.geometry[idx]
            place(env, idx, float(data[5]) + .7, float(data[6]))
        advance(env, state, 15)
        torch.testing.assert_close(2. * env.step_dt * rewards.high_platform_success(env), torch.tensor([2., 0., 0.]))
        advance(env, state, 1)
        self.assertFalse(rewards.high_platform_success(env).any())

    def test_descent_rewards_loaded_new_lower_treads_and_resets_independently(self):
        env, state = course_environment(columns=(7, 10, 13))
        reward = rewards.DescentFootPlacementReward(None, env)
        robot = env.scene["robot"]

        def move_front_feet(step, use_lower_height):
            for idx in range(3):
                tile = state.geometry[idx]
                edge = float(tile[geometry.PLATFORM_END])
                origin = env.scene.env_origins[idx]
                place(env, idx, edge - .3, 2.16)
                robot.data.body_pos_w[idx, :2, 0] = origin[0] + edge + (step - 1) * tile[3] + .09
                if use_lower_height:
                    robot.data.body_pos_w[idx, :2, 2] = origin[2] + 2.16 - step * tile[2] + .04
            advance(env, state, 1)

        env.command_manager.get_command = lambda _: torch.tensor([[.3, 0., 0.], [.3, 0., 0.], [-.3, 0., 0.]])
        state.platform_reached[0] = True
        move_front_feet(1, use_lower_height=True)
        torch.testing.assert_close(env.step_dt * reward(env, "base_velocity", .08), torch.tensor([0., 0., .5]))
        state.platform_reached[1] = True
        torch.testing.assert_close(env.step_dt * reward(env, "base_velocity", .08), torch.tensor([0., .5, 0.]))
        self.assertFalse(reward(env, "base_velocity", .08).any())

        move_front_feet(2, use_lower_height=False)
        self.assertFalse(reward(env, "base_velocity", .08).any())
        move_front_feet(2, use_lower_height=True)
        env.termination_manager.terminated[2] = True
        env.scene["contact_forces"].data.net_forces_w[1, 1, 2] = 0.
        torch.testing.assert_close(env.step_dt * reward(env, "base_velocity", .08), torch.tensor([0., .25, 0.]))

        move_front_feet(1, use_lower_height=True)
        self.assertFalse(reward(env, "base_velocity", .08).any())
        reward.reset(torch.tensor([1]))
        torch.testing.assert_close(env.step_dt * reward(env, "base_velocity", .08), torch.tensor([0., .25, 0.]))

    def test_ascent_shaping_is_inactive_for_top_starts_and_after_summit(self):
        env, state = course_environment()
        for idx in range(3):
            place(env, idx, float(state.geometry[idx, 4]) - .2, 0.)
        sensor = env.scene["contact_forces"]
        sensor.data.last_air_time = torch.tensor([[.12, .21, .30, .8]]).repeat(3, 1)
        sensor.compute_first_contact = lambda dt: torch.ones((3, 4), dtype=torch.bool)
        torch.testing.assert_close(rewards.stair_swing_time(env, "base_velocity"), torch.tensor([0., 2.5, 0.]))
        state.platform_reached[1] = True
        self.assertFalse(rewards.stair_swing_time(env, "base_velocity").any())

    def test_flat_walking_and_stair_roles_use_their_configured_weights(self):
        env, _ = course_environment()
        env.scene["robot"].data.root_lin_vel_b = torch.tensor([[0., 0., 1.]] * 3)
        base_cost = torch.ones(3)
        with patch.multiple(
            rewards.walking, create=True,
            ang_vel_xy_l2=lambda *_: base_cost,
            joint_mirror=lambda *_: base_cost,
            feet_air_time_variance_penalty=lambda *_: base_cost,
        ):
            cases = (
                (rewards.lin_vel_z_l2, (), -4., -.8),
                (rewards.ang_vel_xy_l2, (), -1., -1.),
                (rewards.joint_mirror, (None, None), -.4, -.08),
                (rewards.feet_air_time_variance, (None,), -4., -.8),
            )
            for cost, arguments, flat_weight, stair_weight in cases:
                with self.subTest(term=cost.__name__):
                    weighted = flat_weight * cost(env, *arguments, stair_scale=stair_weight / flat_weight)
                    torch.testing.assert_close(weighted, torch.tensor([flat_weight, stair_weight, stair_weight]))


class DiagonalFootfallTests(unittest.TestCase):
    def setUp(self):
        self.env, _ = course_environment()
        self.commands = torch.tensor([[.30, 0., 0.]] * 3)
        self.env.command_manager.get_command = lambda _: self.commands
        self.contacts = torch.zeros((3, 4), dtype=torch.bool)
        self.air_times = torch.full((3, 4), .15)
        self.env.scene.sensors = {"contact_forces": NS(
            compute_first_contact=lambda _: self.contacts, data=NS(last_air_time=self.air_times),
        )}
        self.sensor_cfg = NS(name="contact_forces", body_ids=[0, 3, 1, 2])
        self.term = rewards.StairDiagonalFootfallReward(None, self.env)

    def land(self, step, feet):
        self.env.common_step_counter = step
        self.contacts.zero_()
        self.contacts[:, list(feet)] = True
        return self.term(self.env, "base_velocity", self.sensor_cfg, stair_scale=.2)

    def test_half_cycle_and_stair_scale(self):
        torch.testing.assert_close(self.land(0, ()), torch.zeros(3))
        self.land(10, (0, 3))
        self.land(20, (1, 2))
        torch.testing.assert_close(self.land(30, (0, 3)), torch.tensor([1., .2, .2]))
        torch.testing.assert_close(self.land(31, ()), torch.tensor([1., .2, .2]))
        torch.testing.assert_close(self.land(50, ()), torch.zeros(3))

        self.term.reset()
        self.land(40, (0, 3))
        self.land(44, (1, 2))
        torch.testing.assert_close(self.land(60, (0, 3)), torch.tensor([.64, .128, .128]))
        torch.testing.assert_close(self.land(61, ()), torch.tensor([.64, .128, .128]))

    def test_reset_and_turning_clear_only_affected_histories(self):
        self.land(10, (0, 3))
        self.land(14, (1, 2))
        self.term.reset(torch.tensor([0]))
        self.commands[1, 2] = .40
        self.land(15, ())
        self.commands[1, 2] = 0.
        torch.testing.assert_close(self.land(30, (0, 3)), torch.tensor([0., 0., .128]))

    def test_group_sync_debounces_short_swing_and_discards_missed_pair(self):
        self.land(10, (0,))
        self.land(12, (3,))
        self.land(21, (1, 2))
        torch.testing.assert_close(self.land(31, (0, 3)), torch.tensor([8/9, 8/45, 8/45]))

        self.term.reset()
        self.land(20, (0,))
        self.air_times[:, 3] = .02
        torch.testing.assert_close(self.land(22, (3,)), torch.zeros(3))
        torch.testing.assert_close(self.land(27, ()), torch.zeros(3))
        self.assertTrue(self.term.foot_steps.lt(0).all())

    def test_repeated_group_clears_credit_and_invalidates_the_old_cycle(self):
        self.land(10, (0, 3))
        self.land(20, (1, 2))
        torch.testing.assert_close(self.land(30, (0, 3)), torch.tensor([1., .2, .2]))
        torch.testing.assert_close(self.land(35, (0, 3)), torch.zeros(3))
        torch.testing.assert_close(self.land(40, (1, 2)), torch.zeros(3))


if __name__ == "__main__":
    unittest.main()
