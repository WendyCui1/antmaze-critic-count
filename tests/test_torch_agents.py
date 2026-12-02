"""CPU tests for the offline learners. Run from the experiment repository root."""

import math
import tempfile
from itertools import product
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from algorithms.torch_agents import ContrastiveActor, create, future_indices


def toy_data():
    rng = np.random.default_rng(7)
    n = 80
    obs = rng.normal(size=(n, 6)).astype(np.float32)
    ends = np.repeat(np.arange(9, n, 10), 10)
    rows = np.arange(n)
    return SimpleNamespace(
        observations=obs, next_observations=obs[np.minimum(rows + 1, ends)],
        actions=rng.uniform(-1, 1, (n, 3)).astype(np.float32),
        rewards=rng.integers(2, size=n).astype(np.float32),
        terminals=(rows == ends).astype(np.float32), valid_indices=rows[rows < ends],
        episode_ends=ends,
    )


@torch.no_grad()
def set_constant_q(head, value):
    for p in head.parameters():
        p.zero_()
    head[-1].bias.fill_(value)


class TorchAgentTests(unittest.TestCase):
    def setUp(self):
        self.data = toy_data()
        self.obs = self.data.observations[:5]
        self.goals = self.obs[:, :2]

    def test_discounted_future_distribution_is_conditional_on_endpoint(self):
        ends = np.full(50000, 110)
        rows = np.full(50000, 10)
        ix = future_indices(rows, ends, np.random.default_rng(4))
        self.assertTrue(np.all((rows < ix) & (ix <= ends)))
        p_early = (1 - .99 ** 30) / (1 - .99 ** 100)
        self.assertAlmostEqual(np.mean(ix <= 40), p_early, delta=0.008)
        np.testing.assert_array_equal(future_indices(rows, rows + 1, np.random.default_rng(3)), rows + 1)

    def test_optimizer_epsilon_matches_each_method(self):
        for method, eps in (("crl", 1e-7), ("td3bc", 1e-8), ("iql", 1e-8)):
            with self.subTest(method=method):
                agent = create(method, 2, 0, self.data, "cpu", True)
                for optimizer in agent.optimizers.values():
                    for group in optimizer.param_groups:
                        self.assertEqual(group["eps"], eps)

    def test_crl_uses_timeout_trajectory_even_across_a_reward_terminal(self):
        rows = np.arange(len(self.data.observations))
        self.data.crl_episode_ends = self.data.episode_ends.copy()
        self.data.crl_valid_indices = rows[rows < self.data.crl_episode_ends]
        self.data.terminals[5] = 1
        self.data.episode_ends[:6] = 5
        agent = create("crl", 2, 9, self.data, "cpu", True)
        agent.sample_rows = lambda: np.full(agent.batch_size, 5)
        self.assertTrue(math.isfinite(agent.update()["critic_loss"]))

    def test_paired_heads_and_noise(self):
        a = create("crl", 2, 3, self.data, "cpu", True)
        b = create("crl", 5, 3, self.data, "cpu", True)
        for name, val in a.state_dict().items():
            torch.testing.assert_close(val, b.state_dict()[name], rtol=0, atol=0)
        for i in range(1, 5):
            self.assertFalse(torch.equal(b.critics[0].goal[0].weight, b.critics[i].goal[0].weight))
            self.assertNotEqual(b.critics[0].goal[0].weight.data_ptr(), b.critics[i].goal[0].weight.data_ptr())
        np.testing.assert_array_equal(a.sample_rows(), b.sample_rows())
        torch.testing.assert_close(a.noise((5, 3)), b.noise((5, 3)), rtol=0, atol=0)
        self.assertFalse(np.allclose(a.act(self.obs, self.goals), a.act(self.obs, self.goals + 1)))

    def test_crl_nce_all_pairs_and_actor_min(self):
        learner = create("crl", 5, 4, self.data, "cpu", True)
        constants = [3.0, -0.5, 0.1, 1.0, -2.0]
        with torch.no_grad():
            for head, c in zip(learner.critics, constants):
                for p in head.parameters():
                    p.zero_()
                head.state_action[-1].bias[0] = c
                head.goal[-1].bias[0] = 1
        metrics = learner.update()
        labels = torch.eye(learner.batch_size)
        expected = torch.stack([F.binary_cross_entropy_with_logits(torch.full_like(labels, c), labels)
                                for c in constants]).mean()
        self.assertAlmostEqual(metrics["critic_loss"], expected.item(), places=6)
        self.assertAlmostEqual(metrics["actor_min_logit"], min(constants), places=6)
        self.assertAlmostEqual(metrics["actor_loss"], 0.05 * metrics["bc_loss"] - .95 * min(constants), places=5)

    def test_bc_saturated_actions_have_finite_gradients_and_correct_tail(self):
        mean = torch.tensor([[0.2, -0.2, 0.0]], requires_grad=True)
        std = torch.full_like(mean, 0.7)
        actions = torch.tensor([[1.0, -1.0, 0.0]])
        logp = ContrastiveActor.log_prob(mean, std, actions)
        cutoff = math.atanh(0.999)
        log_tail = math.log(0.5 * math.erfc((cutoff - .2) / (.7 * math.sqrt(2))) / .001)
        expected = 2 * log_tail - math.log(.7 * math.sqrt(2 * math.pi))
        self.assertAlmostEqual(logp.item(), expected, places=4)
        logp.sum().backward()
        self.assertTrue(torch.isfinite(mean.grad).all())

    def test_every_learner_round_trips_full_training_state(self):
        for method, k in product(("td3bc", "iql", "crl"), (2, 5)):
            with self.subTest(method=method, k=k), tempfile.TemporaryDirectory() as tmp:
                agent = create(method, k, 8, self.data, "cpu", True)
                first = agent.update()
                self.assertTrue(all(math.isfinite(v) for v in first.values()))
                if method == "td3bc":
                    self.assertNotIn("actor_loss", first)
                previous = agent.act(self.obs, self.goals)
                self.assertEqual(previous.shape, (5, 3))
                self.assertTrue(np.all(np.abs(previous) <= 1))
                if method != "crl":
                    np.testing.assert_array_equal(previous, agent.act(self.obs, self.goals + 10))
                path = Path(tmp) / "agent.pt"
                agent.save(path)
                restored = create(method, k, 8, self.data, "cpu", True)
                restored.load(path)
                self.assertEqual(restored.step, 1)
                np.testing.assert_array_equal(previous, restored.act(self.obs, self.goals))
                expected = agent.update()
                self.assertEqual(expected, restored.update())
                self.assertIn("actor_loss", expected)
                self.assertFalse(np.array_equal(previous, agent.act(self.obs, self.goals)))

    def test_td_ensembles_preserve_common_weights_streams_and_independent_targets(self):
        for method in ("td3bc", "iql"):
            with self.subTest(method=method):
                a = create(method, 2, 19, self.data, "cpu", True)
                b = create(method, 5, 19, self.data, "cpu", True)
                for name, val in a.state_dict().items():
                    torch.testing.assert_close(val, b.state_dict()[name], rtol=0, atol=0)
                for _ in range(2):
                    np.testing.assert_array_equal(a.sample_rows(), b.sample_rows())
                    torch.testing.assert_close(a.noise((5, 3)), b.noise((5, 3)), rtol=0, atol=0)
                self.assertEqual(len(b.critics), 5)
                self.assertEqual(len(b.target_critics), 5)
                for i, (head, target) in enumerate(zip(b.critics, b.target_critics)):
                    self.assertTrue(all(p.requires_grad for p in head.parameters()))
                    self.assertFalse(any(p.requires_grad for p in target.parameters()))
                    for p, q in zip(head.parameters(), target.parameters()):
                        self.assertNotEqual(p.data_ptr(), q.data_ptr())
                        torch.testing.assert_close(p, q, rtol=0, atol=0)
                    for other in b.critics[:i]:
                        self.assertNotEqual(head[0].weight.data_ptr(), other[0].weight.data_ptr())
                        self.assertFalse(torch.equal(head[0].weight, other[0].weight))

    def test_td3_fifth_target_sets_backup_and_actor_uses_q1(self):
        agent = create("td3bc", 5, 11, self.data, "cpu", True)
        self.data.actions[:] = 0
        self.data.rewards[:] = 0
        self.data.terminals[:] = False
        with torch.no_grad():
            for p in agent.actor.parameters():
                p.zero_()
        online = (2., 1., 0., -1., -2.)
        frozen = (4., 3., 2., 1., -3.)
        for head, target, q, tq in zip(agent.critics, agent.target_critics, online, frozen):
            set_constant_q(head, q)
            set_constant_q(target, tq)
        # Hold online values fixed during this update, leaving its gradients
        # observable. The second update is where TD3+BC updates the actor.
        agent.optimizers["critics"].param_groups[0]["lr"] = 0.
        agent.step = 1
        metrics = agent.update()
        target_value = .99 * min(frozen)
        self.assertAlmostEqual(metrics["critic_loss"], sum((q - target_value)**2 for q in online), places=5)
        # BC is zero. The sign differentiates Q1 (+2) from the ensemble minimum (-2).
        self.assertAlmostEqual(metrics["actor_loss"], -2.5, places=6)
        for head, target, q, tq in zip(agent.critics, agent.target_critics, online, frozen):
            self.assertAlmostEqual(head[-1].bias.grad.item(), 2 * (q - target_value), places=5)
            self.assertAlmostEqual(target[-1].bias.item(), .995 * tq + .005 * q, places=5)

    def test_iql_fifth_target_controls_expectile_and_actor_but_qs_bootstrap_v(self):
        agent = create("iql", 5, 17, self.data, "cpu", True)
        rows = self.data.valid_indices[:agent.batch_size]
        agent.sample_rows = lambda: rows
        self.data.terminals[:] = False
        self.data.rewards[:] = 1
        set_constant_q(agent.value, .2)
        target_min = .15
        online = (0., -1., 2., 1., 3.)
        for head, target, q, tq in zip(agent.critics, agent.target_critics, online, (4., 2., 1., 3., target_min)):
            set_constant_q(head, q)
            set_constant_q(target, tq)
        obs, action, next_obs, _, _ = agent.transition()
        with torch.no_grad():
            mean = agent.actor(obs)
            std = agent.actor.log_std.clamp(-5, 2).exp()
            log_prob = torch.distributions.Normal(mean, std).log_prob(action).sum(-1)
        metrics = agent.update()
        self.assertAlmostEqual(metrics["value_loss"], .1 * (target_min - .2)**2, places=7)
        with torch.no_grad():
            new_v = agent.value(obs).flatten()
            self.assertTrue((new_v < .2).all())
            expected_actor = -(torch.exp(10 * (target_min - new_v)) * log_prob).mean()
            # r - 1 = 0. The Bellman target therefore isolates the V bootstrap.
            backup = .99 * agent.value(next_obs).flatten()
            mse = sum((q - backup).square().mean() for q in online)
        self.assertAlmostEqual(metrics["actor_loss"], expected_actor.item(), places=6)
        self.assertAlmostEqual(metrics["critic_loss"], mse.item(), places=5)
        for head, q in zip(agent.critics, online):
            self.assertAlmostEqual(head[-1].bias.grad.item(), 2 * (q - backup.mean().item()), places=5)

    def test_baseline_reward_and_terminal_masks(self):
        # Constant targets expose reward shifts and whether the bootstrap
        # survives on a nonterminal row. Zero online Q makes MSE inspectable.
        for method in ("td3bc", "iql"):
            with self.subTest(method=method):
                agent = create(method, 2, 0, self.data, "cpu", True)
                self.data.terminals[:] = np.arange(len(self.data.terminals)) % 2
                self.data.rewards[:] = 1.0
                rows = self.data.valid_indices[:agent.batch_size]
                agent.sample_rows = lambda: rows
                with torch.no_grad():
                    for p in agent.critics.parameters():
                        p.zero_()
                    for head in agent.target_critics:
                        for p in head.parameters():
                            p.zero_()
                        head[-1].bias.fill_(2.)
                    if method == "iql":
                        for p in agent.value.parameters():
                            p.zero_()
                        agent.value[-1].bias.fill_(2.)
                reward = 1.0 if method == "td3bc" else 0.0
                target = reward + .99 * (1 - self.data.terminals[rows]) * 2.
                self.assertAlmostEqual(agent.update()["critic_loss"], 2 * np.mean(target ** 2), places=4)


if __name__ == "__main__":
    unittest.main()
