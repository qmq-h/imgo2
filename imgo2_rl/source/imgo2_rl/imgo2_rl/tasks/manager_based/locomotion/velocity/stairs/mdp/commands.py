"""Ordinary flat velocity commands and forward, heading-corrected stair commands."""

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi

from .state import task_state


class StairVelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        stairs = task_state(self._env).stairs[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device)[stairs]
        self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.stair_speed_range)
        self.vel_command_b[ids, 1:] = 0.
        self.is_standing_env[ids] = False

    def _update_command(self):
        super()._update_command()
        stairs = task_state(self._env).stairs
        # The training command source steers along the known world +X route.
        # It does not add a terrain observation to the actor.
        error = wrap_to_pi(-self.robot.data.heading_w[stairs])
        self.vel_command_b[stairs, 2] = (self.cfg.stair_heading_gain * error).clamp(-.5, .5)


@configclass
class StairVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type = StairVelocityCommand
    stair_speed_range: tuple[float, float] = (.25, .40)
    stair_heading_gain: float = 1.
