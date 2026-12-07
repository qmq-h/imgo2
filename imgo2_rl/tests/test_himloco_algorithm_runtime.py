"""CPU checks of the real HIM learning code, without Isaac or robot physics.

Requires torch in the selected interpreter. These checks do not validate the
observation contract, wrapper history, rewards, or locomotion performance.
"""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch


LAB = Path(__file__).resolve().parents[1] / "scripts/rl_lab/rl_lab"
PACKAGE = "_imgo2_him_runtime_check"


def load_runtime():
    # Isolate the real source modules from rl_lab.__init__ and Isaac imports.
    for suffix in ("", ".modules", ".storage", ".algorithms", ".envs", ".runners"):
        name = PACKAGE + suffix
        module = types.ModuleType(name)
        module.__path__ = [str(LAB / suffix.lstrip("."))]
        sys.modules[name] = module

    def load(relative):
        name = PACKAGE + "." + relative.replace("/", ".")
        spec = importlib.util.spec_from_file_location(name, LAB / (relative + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("modules/him_estimator")
    actor = load("modules/him_actor_critic").HIMActorCritic
    storage = load("storage/him_rollout_storage").HIMRolloutStorage
    sys.modules[PACKAGE + ".modules"].HIMActorCritic = actor
    sys.modules[PACKAGE + ".storage"].HIMRolloutStorage = storage
    algorithm = load("algorithms/him_ppo").HIMPPO
    sys.modules[PACKAGE + ".algorithms"].HIMPPO = algorithm
    sys.modules[PACKAGE + ".envs"].VecEnv = object
    runner = load("runners/him_on_policy_runner").HIMOnPolicyRunner
    return actor, storage, algorithm, runner


Actor, Storage, Algorithm, Runner = load_runtime()


class HIMAlgorithmRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1130)
        torch.set_num_threads(1)
        # Keep production Actor/Critic dimensions; critic=235 is synthetic here.
        with contextlib.redirect_stdout(io.StringIO()):
            self.actor = Actor(270, 235, 45, 12)
        self.algorithm = Algorithm(
            self.actor, num_learning_epochs=5, num_mini_batches=4,
            clip_param=0.2, gamma=0.99, lam=0.95, value_loss_coef=1.0,
            entropy_coef=0.01, learning_rate=0.001, max_grad_norm=1.0,
            schedule="adaptive", desired_kl=0.01, device="cpu",
        )

    def test_two_rollout_updates_are_finite_and_update_all_networks(self):
        algorithm = self.algorithm
        algorithm.init_storage(16, 8, [270], [235], [12])
        groups = (self.actor.actor, self.actor.critic, self.actor.estimator)
        before = [[p.detach().clone() for p in group.parameters()] for group in groups]
        original_update = self.actor.estimator.update
        observed_losses = []

        def measured_update(*args, **kwargs):
            result = original_update(*args, **kwargs)
            observed_losses.append(result)
            return result

        self.actor.estimator.update = measured_update
        for _ in range(2):
            observed_losses.clear()
            with torch.inference_mode():
                for step in range(8):
                    obs = torch.randn(16, 270) * 0.1
                    critic = torch.randn(16, 235) * 0.1
                    actions = algorithm.act(obs, critic)
                    self.assertEqual(tuple(actions.shape), (16, 12))
                    dones = torch.zeros(16, dtype=torch.long)
                    timeouts = torch.zeros(16, dtype=torch.bool)
                    if step == 3:
                        dones[:2] = 1
                        timeouts[0] = True
                    algorithm.process_env_step(
                        torch.rand(16) * 0.02, dones,
                        {"time_outs": timeouts}, torch.randn(16, 235) * 0.1,
                    )
                algorithm.compute_returns(torch.randn(16, 235) * 0.1)
            self.assertTrue(torch.isfinite(algorithm.storage.returns).all())
            losses = algorithm.update()
            self.assertTrue(torch.isfinite(torch.tensor(losses)).all())
            self.assertEqual(len(observed_losses), 20)
            self.assertEqual(algorithm.storage.step, 0)
            # Report the actual logging discrepancy without treating it as fixed.
            actual_mean = torch.tensor(observed_losses).mean(dim=0)
            print({"reported_estimator_losses": list(losses[2:]),
                   "measured_minibatch_means": actual_mean.tolist()})
            self.assertTrue((self.actor.std > 0).all())
            for parameter in self.actor.parameters():
                self.assertTrue(torch.isfinite(parameter).all())
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all())
        for group, old in zip(groups, before):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(group.parameters(), old)))

    def test_actor_gradient_does_not_update_estimator(self):
        self.actor.zero_grad(set_to_none=True)
        self.actor.act(torch.randn(8, 270) * 0.1)
        self.actor.action_mean.square().mean().backward()
        self.assertTrue(any(p.grad is not None for p in self.actor.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in self.actor.estimator.parameters()))

    def test_gae_stops_at_terminal_boundaries(self):
        storage = Storage(2, 3, [270], [235], [12])
        storage.rewards[:, :, 0] = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        storage.values[:, :, 0] = torch.tensor([[.1, .2], [.3, .4], [.5, .6]])
        storage.dones[1, 0, 0] = 1
        last_values = torch.tensor([[.7], [.8]])
        gamma, lam = .99, .95
        expected = torch.zeros_like(storage.returns)
        # Independently enumerate each finite GAE sum until its next terminal.
        for env_id in range(2):
            for start in range(3):
                advantage = 0.
                for offset, step in enumerate(range(start, 3)):
                    live = 1. - float(storage.dones[step, env_id, 0])
                    next_value = (last_values[env_id, 0] if step == 2
                                  else storage.values[step + 1, env_id, 0])
                    delta = (storage.rewards[step, env_id, 0] + gamma * live * next_value
                             - storage.values[step, env_id, 0])
                    advantage += (gamma * lam) ** offset * delta
                    if not live:
                        break
                expected[start, env_id, 0] = advantage + storage.values[start, env_id, 0]
        storage.compute_returns(last_values, gamma, lam)
        torch.testing.assert_close(storage.returns, expected)

    def test_checkpoint_restores_inference_and_optimizer_state(self):
        # Populate both Adam states before checking their serialization.
        self.actor.estimator.update(torch.randn(8, 270) * .1, torch.randn(8, 235) * .1)
        self.algorithm.optimizer.zero_grad(set_to_none=True)
        self.actor.act(torch.randn(8, 270) * .1)
        loss = self.actor.action_mean.square().mean() + self.actor.evaluate(torch.randn(8, 235)).square().mean()
        loss.backward()
        self.algorithm.optimizer.step()
        observations = torch.randn(8, 270) * .1
        with torch.no_grad():
            expected = self.actor.act_inference(observations).clone()
        runner = object.__new__(Runner)
        runner.alg = self.algorithm
        runner.current_learning_iteration = 7
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "model.pt")
            runner.save(checkpoint, infos={"scope": "CPU synthetic inputs"})
            with torch.no_grad():
                for parameter in self.actor.parameters():
                    parameter.add_(1.)
            self.assertEqual(runner.load(checkpoint), {"scope": "CPU synthetic inputs"})
        self.assertEqual(runner.current_learning_iteration, 7)
        self.assertTrue(self.algorithm.optimizer.state)
        self.assertTrue(self.actor.estimator.optimizer.state)
        with torch.no_grad():
            torch.testing.assert_close(self.actor.act_inference(observations), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
