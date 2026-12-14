"""Compact comparison policies for the governors' eight priorities.

Every rollout uses the same environment transition and per-governor rewards.
The continuous policies allocate a simplex; discrete policies allocate one hot.
"""

from collections import deque
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic, write


NAMES = (
    "HAPPO", "IPPO", "MADDPG", "MATD3", "Double Dueling DQN",
    "MPC", "Rule-Based", "Random Feasible",
)
GOVERNORS = 18
OBSERVATIONS = 24
PRIORITIES = 8
HORIZON = 8
GAMMA = 0.97
GAE_LAMBDA = 0.95
CLIP = 0.2
BATCH = 16
REPLAY_CAPACITY = 256
VERSION = 1


def _tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float32)


def _weights(values):
    positive = np.maximum(values, 0).astype(np.float32)
    totals = positive.sum(axis=-1, keepdims=True)
    return np.divide(positive, totals, out=np.full_like(positive, 1 / PRIORITIES), where=totals > 0)


def _one_hot(actions):
    return np.eye(PRIORITIES, dtype=np.float32)[actions]


def _mlp(inputs, outputs, width=48):
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, outputs))


class _LocalNetworks(nn.Module):
    """Independent two-layer networks evaluated in one batched operation."""

    def __init__(self, outputs, width=32):
        super().__init__()
        first_bound = OBSERVATIONS ** -0.5
        final_bound = width ** -0.5
        self.weight0 = nn.Parameter(torch.empty(GOVERNORS, width, OBSERVATIONS).uniform_(-first_bound, first_bound))
        self.bias0 = nn.Parameter(torch.empty(GOVERNORS, 1, width).uniform_(-first_bound, first_bound))
        self.weight1 = nn.Parameter(torch.empty(GOVERNORS, outputs, width).uniform_(-final_bound, final_bound))
        self.bias1 = nn.Parameter(torch.empty(GOVERNORS, 1, outputs).uniform_(-final_bound, final_bound))

    def forward(self, observation):
        agents_first = observation.transpose(0, 1)
        hidden = torch.tanh(agents_first @ self.weight0.transpose(1, 2) + self.bias0)
        return (hidden @ self.weight1.transpose(1, 2) + self.bias1).transpose(0, 1)


def _optimization(loss, optimizer, model):
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite baseline loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient = nn.utils.clip_grad_norm_(model.parameters(), 0.8, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": float(loss.detach()), "gradient_norm": float(gradient)}


def _polyak(target, online, fraction=0.02):
    with torch.no_grad():
        for target_parameter, parameter in zip(target.parameters(), online.parameters()):
            target_parameter.lerp_(parameter, fraction)


def _discounted_advantages(reward, values):
    advantage = torch.empty_like(reward)
    accumulator = torch.zeros_like(reward[0])
    next_value = torch.zeros_like(reward[0])
    for index in reversed(range(len(reward))):
        delta = reward[index] + GAMMA * next_value - values[index]
        accumulator = delta + GAMMA * GAE_LAMBDA * accumulator
        advantage[index] = accumulator
        next_value = values[index]
    targets = advantage + values
    normalized = (advantage - advantage.mean(dim=0)) / advantage.std(dim=0, unbiased=False).clamp_min(1e-6)
    return normalized, targets


def _ppo_objective(distribution, action, previous_log_prob, advantage, correction=1.0):
    log_prob = distribution.log_prob(action)
    ratio = (log_prob - previous_log_prob).exp()
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
    entropy = distribution.entropy().mean()
    kl = (ratio - 1 - (log_prob - previous_log_prob)).mean()
    objective = torch.minimum(ratio * advantage, clipped * advantage)
    return -(objective * correction).mean() - 0.01 * entropy, entropy, kl


class _PPO:
    def __init__(self, sequential):
        self.sequential = sequential
        if sequential:
            self.actor = nn.ModuleList(_mlp(OBSERVATIONS, PRIORITIES, width=32) for _ in range(GOVERNORS))
            self.critic = _mlp(GOVERNORS * OBSERVATIONS, GOVERNORS, width=64)
            self.actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=3e-4) for actor in self.actor]
        else:
            self.actor = _LocalNetworks(PRIORITIES)
            self.critic = _LocalNetworks(1)
            self.actor_optimizers = [torch.optim.Adam(self.actor.parameters(), lr=3e-4)]
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=5e-4)
        self.policy_updates = 0
        self.gradient_updates = 0

    def _logits(self, obs):
        if self.sequential:
            return torch.stack([actor(obs[:, index]) for index, actor in enumerate(self.actor)], dim=1)
        return self.actor(obs)

    def _values(self, obs):
        if self.sequential:
            return self.critic(obs.flatten(start_dim=1))
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, rng, training):
        logits = self._logits(_tensor(obs)[None])[0]
        if not training:
            return _one_hot(logits.argmax(dim=-1).numpy())
        probabilities = logits.softmax(dim=-1).numpy()
        uniform = rng.random((GOVERNORS, 1))
        action = (uniform > probabilities.cumsum(axis=-1)).sum(axis=-1).clip(0, PRIORITIES - 1)
        return _one_hot(action)

    def fit(self, rollout, rng):
        observations, weights, rewards, _, _ = map(_tensor, zip(*rollout))
        actions = weights.argmax(dim=-1)
        categorical = torch.distributions.Categorical
        with torch.no_grad():
            values = self._values(observations)
            old = categorical(logits=self._logits(observations)).log_prob(actions)
            advantage, targets = _discounted_advantages(rewards, values)
        for _ in range(3):
            value_loss = F.mse_loss(self._values(observations), targets)
            critic_stats = _optimization(value_loss, self.critic_optimizer, self.critic)
            self.gradient_updates += 1
        if self.sequential:
            stats = self._fit_sequential(observations, actions, old, advantage, rng)
        else:
            stats = self._fit_independent(observations, actions, old, advantage)
        return {**stats, "value_loss": critic_stats["loss"]}

    def _fit_independent(self, obs, actions, old, advantage):
        for _ in range(3):
            distribution = torch.distributions.Categorical(logits=self.actor(obs))
            loss, entropy, kl = _ppo_objective(distribution, actions, old, advantage)
            if float(kl.detach()) > 0.03:
                break
            stats = _optimization(loss, self.actor_optimizers[0], self.actor)
            self.policy_updates += 1
            self.gradient_updates += 1
        return {**stats, "entropy": float(entropy.detach()), "approx_kl": float(kl.detach())}

    def _fit_sequential(self, obs, actions, old, advantage, rng):
        # The next governor's surrogate is reweighted by the joint likelihood
        # change of all governors already updated on the same on-policy rollout.
        previous_log_ratios = torch.zeros_like(old[:, 0])
        stats = []
        categorical = torch.distributions.Categorical
        for agent in rng.permutation(GOVERNORS):
            actor = self.actor[agent]
            for _ in range(3):
                distribution = categorical(logits=actor(obs[:, agent]))
                loss, entropy, kl = _ppo_objective(
                    distribution, actions[:, agent], old[:, agent], advantage[:, agent],
                    correction=previous_log_ratios.exp(),
                )
                if float(kl.detach()) > 0.03:
                    break
                update = _optimization(loss, self.actor_optimizers[agent], actor)
                stats.append({**update, "entropy": float(entropy.detach()), "approx_kl": float(kl.detach())})
                self.policy_updates += 1
                self.gradient_updates += 1
            with torch.no_grad():
                updated_log_prob = categorical(logits=actor(obs[:, agent])).log_prob(actions[:, agent])
                previous_log_ratios += updated_log_prob - old[:, agent]
        return {key: float(np.mean([row[key] for row in stats])) for key in stats[0]}

    def state(self):
        return {
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "actors_optim": [optimizer.state_dict() for optimizer in self.actor_optimizers],
            "critic_optim": self.critic_optimizer.state_dict(),
            "policy_updates": self.policy_updates, "gradient_updates": self.gradient_updates,
        }

    def restore(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        for optimizer, saved in zip(self.actor_optimizers, state["actors_optim"]):
            optimizer.load_state_dict(saved)
        self.critic_optimizer.load_state_dict(state["critic_optim"])
        self.policy_updates = state["policy_updates"]
        self.gradient_updates = state["gradient_updates"]


class _DuelingQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = _LocalNetworks(PRIORITIES + 1)

    def forward(self, obs):
        result = self.heads(obs)
        value = result[..., :1]
        advantage = result[..., 1:]
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class _ReplayLearner:
    def __init__(self):
        self.replay = deque(maxlen=REPLAY_CAPACITY)
        self.policy_updates = 0
        self.gradient_updates = 0

    def fit(self, rollout, rng):
        stats = {}
        for transition in rollout:
            self.replay.append(transition)
            if len(self.replay) >= BATCH:
                indices = rng.choice(len(self.replay), size=BATCH, replace=False)
                batch = map(_tensor, zip(*(self.replay[index] for index in indices)))
                stats.update(self._update(*batch, rng))
        return stats

    def _replay_state(self):
        return {
            "replay": list(map(_tensor, zip(*self.replay))),
            "policy_updates": self.policy_updates, "gradient_updates": self.gradient_updates,
        }

    def _restore_replay(self, state):
        self.replay.extend(zip(*(item.numpy() for item in state["replay"])))
        self.policy_updates = state["policy_updates"]
        self.gradient_updates = state["gradient_updates"]


class _DoubleDuelingDQN(_ReplayLearner):
    def __init__(self):
        super().__init__()
        self.online = _DuelingQ()
        self.target = deepcopy(self.online)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=5e-4)

    @torch.no_grad()
    def act(self, obs, rng, training):
        action = self.online(_tensor(obs)[None])[0].argmax(dim=-1).numpy()
        if training:
            epsilon = max(0.10, 0.85 - 0.008 * self.policy_updates)
            action = np.where(rng.random(GOVERNORS) < epsilon, rng.integers(PRIORITIES, size=GOVERNORS), action)
        return _one_hot(action)

    def _update(self, obs, weights, reward, next_obs, terminal, rng):
        action = weights.argmax(dim=-1, keepdim=True)
        with torch.no_grad():
            next_action = self.online(next_obs).argmax(dim=-1, keepdim=True)
            future = self.target(next_obs).gather(dim=-1, index=next_action).squeeze(-1)
            target = reward + GAMMA * (1 - terminal[:, None]) * future
        estimate = self.online(obs).gather(dim=-1, index=action).squeeze(-1)
        stats = _optimization(F.smooth_l1_loss(estimate, target), self.optimizer, self.online)
        _polyak(self.target, self.online)
        self.policy_updates += 1
        self.gradient_updates += 1
        return stats

    def state(self):
        return {
            **self._replay_state(), "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def restore(self, state):
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._restore_replay(state)


class _DeterministicActorCritic(_ReplayLearner):
    def __init__(self, twin):
        super().__init__()
        self.twin = twin
        self.actor = _LocalNetworks(PRIORITIES)
        self.critics = nn.ModuleList(
            _mlp(GOVERNORS * (OBSERVATIONS + PRIORITIES), GOVERNORS, width=64)
            for _ in range(2 if twin else 1)
        )
        self.actor_target = deepcopy(self.actor)
        self.critic_targets = deepcopy(self.critics)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=7e-4)

    @torch.no_grad()
    def act(self, obs, rng, training):
        action = self.actor(_tensor(obs)[None]).softmax(dim=-1)[0].numpy()
        if training:
            return _weights(action + rng.normal(0, 0.13, size=action.shape))
        return action

    def _update(self, obs, action, reward, next_obs, terminal, rng):
        with torch.no_grad():
            target_action = self.actor_target(next_obs).softmax(dim=-1)
            if self.twin:
                noise = np.clip(rng.normal(0, 0.12, size=target_action.shape), -0.24, 0.24)
                target_action = _tensor(_weights(target_action.numpy() + noise))
            target_input = torch.cat((next_obs.flatten(1), target_action.flatten(1)), dim=-1)
            future = torch.stack([critic(target_input) for critic in self.critic_targets]).min(dim=0).values
            target = reward + GAMMA * (1 - terminal[:, None]) * future
        critic_input = torch.cat((obs.flatten(1), action.flatten(1)), dim=-1)
        losses = [F.smooth_l1_loss(critic(critic_input), target) for critic in self.critics]
        critic_stats = _optimization(torch.stack(losses).sum(), self.critic_optimizer, self.critics)
        self.gradient_updates += 1
        stats = {"critic_loss": critic_stats["loss"], "critic_gradient_norm": critic_stats["gradient_norm"]}
        critic_updates = self.gradient_updates - self.policy_updates
        if not self.twin or critic_updates % 2 == 0:
            stats = {**stats, **self._update_actor(obs, action)}
            _polyak(self.actor_target, self.actor)
            _polyak(self.critic_targets, self.critics)
        return stats

    def _update_actor(self, obs, action):
        # Q_i takes all observations and actions. Its actor gradient applies to
        # governor i only, with the other governors' recorded actions held fixed.
        online = self.actor(obs).softmax(dim=-1)
        active = torch.eye(GOVERNORS, dtype=torch.bool)[None, :, :, None]
        joint_actions = torch.where(active, online[:, None], action[:, None]).flatten(start_dim=2)
        joint_observations = obs.flatten(1)[:, None].expand(-1, GOVERNORS, -1)
        critic_input = torch.cat((joint_observations, joint_actions), dim=-1)
        critic = self.critics[0]
        critic.requires_grad_(False)
        try:
            actor_loss = -critic(critic_input).diagonal(dim1=1, dim2=2).mean()
            stats = _optimization(actor_loss, self.actor_optimizer, self.actor)
        finally:
            critic.requires_grad_(True)
        self.policy_updates += 1
        self.gradient_updates += 1
        return {"actor_loss": stats["loss"], "actor_gradient_norm": stats["gradient_norm"]}

    def state(self):
        return {
            **self._replay_state(), "actor": self.actor.state_dict(), "critics": self.critics.state_dict(),
            "actor_target": self.actor_target.state_dict(), "critic_targets": self.critic_targets.state_dict(),
            "actor_optim": self.actor_optimizer.state_dict(), "critic_optim": self.critic_optimizer.state_dict(),
        }

    def restore(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critics.load_state_dict(state["critics"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic_targets.load_state_dict(state["critic_targets"])
        self.actor_optimizer.load_state_dict(state["actor_optim"])
        self.critic_optimizer.load_state_dict(state["critic_optim"])
        self._restore_replay(state)


def _rule(obs):
    levels = np.clip(obs[:, :PRIORITIES], -1, 1)
    preferences = _weights(obs[:, PRIORITIES:2 * PRIORITIES])
    return _weights(preferences * (1.3 - 0.7 * levels))


def _mpc(env, obs, deadline):
    rule = _rule(obs)
    uniform = np.full((GOVERNORS, PRIORITIES), 1 / PRIORITIES, dtype=np.float32)
    biggest = np.argsort(rule.mean(axis=0))[-2:]
    candidates = [rule, uniform, _one_hot(rule.argmax(axis=1))]
    candidates.extend(0.5 * rule + 0.5 * weights for weights in np.eye(PRIORITIES, dtype=np.float32)[biggest])
    best = rule
    best_score = -np.inf
    for candidate in candidates:
        if _expired(deadline):
            break
        model = env.clone()
        score = float(np.mean(model.step(candidate.copy())))
        if _expired(deadline):
            break
        score += GAMMA * float(np.mean(model.step(_rule(_observation(model)))))
        if score > best_score:
            best, best_score = candidate, score
    return best


def _act(name, learner, env, obs, rng, training, deadline=None):
    if learner is not None:
        return learner.act(obs, rng, training)
    if name == "MPC":
        return _mpc(env, obs, deadline)
    if name == "Rule-Based":
        return _rule(obs)
    return rng.dirichlet(np.ones(PRIORITIES), size=GOVERNORS).astype(np.float32)


def _learner(name, seed):
    if name not in NAMES:
        raise ValueError(f"unknown baseline {name!r}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if name in ("HAPPO", "IPPO"):
            return _PPO(sequential=name == "HAPPO")
        if name in ("MADDPG", "MATD3"):
            return _DeterministicActorCritic(twin=name == "MATD3")
        if name == "Double Dueling DQN":
            return _DoubleDuelingDQN()
        return None


def _paths(name, out):
    stem = name.lower().replace(" ", "_").replace("-", "_")
    return Path(out) / f"{stem}.pt", Path(out) / f"{stem}.json"


def _read(name, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("version") != VERSION or state.get("name") != name:
        raise ValueError(f"incompatible baseline checkpoint {checkpoint}")
    return state


def _observation(env):
    observation = np.array(env.obs(), dtype=np.float32, copy=True)
    if observation.shape != (GOVERNORS, OBSERVATIONS) or not np.isfinite(observation).all():
        raise ValueError("a baseline requires 18 finite observations with 24 features each")
    return observation


def _expired(deadline):
    return deadline is not None and time.monotonic() >= deadline


def run(name, make_env, out, seed=73, steps=96, deadline=None):
    """Train or evaluate up to a cumulative target of annual transitions.

    Commits are made after complete eight-year episodes. Deadlines do not
    commit incomplete episodes. MPC's transitions on clones are uncounted.
    """
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    started = time.monotonic()
    learner = _learner(name, seed)
    checkpoint, report = _paths(name, out)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    curve = []
    if checkpoint.exists():
        saved = _read(name, checkpoint)
        if saved["seed"] != seed:
            raise ValueError(f"baseline checkpoint seed differs from the requested seed {seed}")
        rng.bit_generator.state = saved["rng"]
        curve = saved["curve"]
        if learner is not None:
            learner.restore(saved["learner"])

    for episode in range(len(curve), steps // HORIZON):
        if _expired(deadline):
            break
        episode_seed = int(np.random.SeedSequence([seed, episode]).generate_state(1)[0])
        env = make_env(episode_seed)
        rollout = []
        obs = _observation(env)
        for year in range(HORIZON):
            if _expired(deadline):
                break
            weights = _act(name, learner, env, obs, rng, True, deadline)
            if _expired(deadline):
                break
            reward = np.array(env.step(weights.copy()), dtype=np.float32, copy=True)
            if reward.shape != (GOVERNORS,) or not np.isfinite(reward).all():
                raise ValueError("the baseline environment must return one finite reward per governor")
            terminal = year == HORIZON - 1
            next_obs = np.zeros_like(obs) if terminal else _observation(env)
            rollout.append((obs, weights, reward, next_obs, terminal))
            obs = next_obs
        if len(rollout) < HORIZON or _expired(deadline):
            break
        stats = {} if learner is None else learner.fit(rollout, rng)
        reward_mean = float(np.mean([transition[2] for transition in rollout], dtype=np.float64))
        curve.append({"steps": (episode + 1) * HORIZON, "mean_reward": reward_mean, **stats})
        state = {
            "version": VERSION, "name": name, "seed": seed, "rng": rng.bit_generator.state,
            "curve": curve, "learner": None if learner is None else learner.state(),
        }
        with BytesIO() as data:
            torch.save(state, data)
            atomic(checkpoint, data.getvalue())

    completed_steps = len(curve) * HORIZON
    policy_updates = 0 if learner is None else learner.policy_updates
    status = "completed"
    if completed_steps < steps // HORIZON * HORIZON:
        status = "deadline_reached"
    elif not curve or (learner is not None and policy_updates == 0):
        status = "insufficient_steps"
    result = {
        "name": name, "seed": seed, "status": status, "steps": completed_steps,
        "requested_steps": steps, "episode_aligned_steps": steps // HORIZON * HORIZON,
        "episodes": len(curve), "trained": policy_updates > 0,
        "policy_updates": policy_updates, "gradient_updates": 0 if learner is None else learner.gradient_updates,
        "mean_reward": float(np.mean([row["mean_reward"] for row in curve])) if curve else None,
        "curve": curve, "checkpoint": checkpoint.name if checkpoint.exists() else None,
        "elapsed_seconds": time.monotonic() - started,
    }
    write(report, result)
    return result


def load(name, out):
    """Return an execution-only policy accepting the live environment."""
    checkpoint, _ = _paths(name, out)
    state = _read(name, checkpoint) if checkpoint.exists() else None
    seed = 73 if state is None else state["seed"]
    learner = _learner(name, seed)
    if learner is not None:
        if state is None or state["learner"]["policy_updates"] == 0:
            raise ValueError(f"{name} has no trained checkpoint at {checkpoint}")
        if name == "Double Dueling DQN":
            learner.online.load_state_dict(state["learner"]["online"])
        else:
            learner.actor.load_state_dict(state["learner"]["actor"])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))

    def policy(env):
        return _act(name, learner, env, _observation(env), rng, False)

    return policy
