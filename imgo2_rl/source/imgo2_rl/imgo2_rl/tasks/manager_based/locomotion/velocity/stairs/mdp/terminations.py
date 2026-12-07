"""Route failures, falls, and successful/flat tile exits are distinct."""

from ..geometry import ASCENT_ONLY
from .state import task_state


def stair_route_failure(env):
    state = task_state(env).update()
    pos = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    data = state.geometry
    outside = (pos[:, 1].abs() > data[:, 9]) | (pos[:, 0] < data[:, 7])
    outside |= (pos[:, 0] > data[:, 8]) & ~state.success
    return state.stairs & outside


def fallen(env):
    state = task_state(env).update()
    robot = env.scene["robot"]
    pos = robot.data.root_pos_w - env.scene.env_origins
    ground = state.height_at(pos[:, :2])
    return (robot.data.projected_gravity_b[:, 2] > -.5) | (pos[:, 2] - ground < .10)


def tile_exit(env):
    state = task_state(env).update()
    pos = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    data = state.geometry
    flat_exit = ~state.stairs & (
        (pos[:, 0] < data[:, 7]) | (pos[:, 0] > data[:, 8])
        | (pos[:, 1].abs() > env.cfg.scene.terrain.terrain_generator.size[1] / 2 - .3)
    )
    return flat_exit | (state.stairs & state.success & (pos[:, 0] > data[:, 8]))


def ascent_only_complete(env):
    state = task_state(env).update()
    return state.geometry[:, ASCENT_ONLY].bool() & state.success
