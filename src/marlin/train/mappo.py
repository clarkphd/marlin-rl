"""Multi-agent proximal policy optimisation with a shared policy.

The algorithm of Yu et al., "The surprising effectiveness of PPO in
cooperative multi-agent games" (NeurIPS 2022): every agent acts from its
own observation through one shared actor, and one critic that sees all
agents' observations and the task's global state gives the value used in
training. Only the actor is needed to act afterwards.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from marlin.train.vector import SerialEnvs, VectorEnv


@dataclass
class MappoConfig:
    total_steps: int = 2_000_000
    n_envs: int = 16
    rollout_steps: int = 256
    epochs: int = 5
    #: Experience per gradient step; an update makes
    #: ``epochs * batch / minibatch_size`` of them.
    minibatch_size: int = 4096
    learning_rate: float = 3e-4
    #: Steps at the end over which the learning rate falls evenly to zero.
    settle_steps: int = 0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_weight: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    seed: int = 0
    checkpoint_every: int = 20
    torch_threads: int = 4


def _mlp(inputs: int, hidden: int, outputs: int, gain: float) -> nn.Sequential:
    layers = [nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()]
    last = nn.Linear(hidden, outputs)
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, 2**0.5)
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(last.weight, gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class ActorCritic(nn.Module):
    def __init__(
        self, obs_size: int, n_agents: int, state_size: int, n_actions: int, hidden: int
    ) -> None:
        super().__init__()
        self.actor = _mlp(obs_size, hidden, n_actions, 0.01)
        self.critic = _mlp(obs_size * n_agents + state_size, hidden, 1, 1.0)
        # Running mean and variance of the inputs; they travel with the weights.
        self.obs_mean: torch.Tensor
        self.obs_var: torch.Tensor
        self.state_mean: torch.Tensor
        self.state_var: torch.Tensor
        self.seen: torch.Tensor
        self.register_buffer("obs_mean", torch.zeros(obs_size))
        self.register_buffer("obs_var", torch.ones(obs_size))
        self.register_buffer("state_mean", torch.zeros(state_size))
        self.register_buffer("state_var", torch.ones(state_size))
        self.register_buffer("seen", torch.zeros(()))

    def _obs(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-6)).clamp(-10.0, 10.0)

    def policy(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.actor(self._obs(obs)))

    def value(self, obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Team value from every agent's observation (..., agents, obs) and the state."""
        scaled = ((state - self.state_mean) / torch.sqrt(self.state_var + 1e-6)).clamp(-10.0, 10.0)
        joint = torch.cat([self._obs(obs).flatten(-2), scaled], dim=-1)
        return self.critic(joint).squeeze(-1)

    @torch.no_grad()
    def see(self, obs: torch.Tensor, alive: torch.Tensor, state: torch.Tensor) -> None:
        """Fold a batch of observations, alive masks and states into the input statistics."""
        rows = obs[alive > 0]
        if rows.shape[0] < 2:
            return
        old, new = float(self.seen), float(rows.shape[0])
        total = old + new
        for mean, var, batch in (
            (self.obs_mean, self.obs_var, rows),
            (self.state_mean, self.state_var, state),
        ):
            batch_mean, batch_var = batch.mean(0), batch.var(0, unbiased=False)
            delta = batch_mean - mean
            var.copy_((var * old + batch_var * new + delta**2 * old * new / total) / total)
            mean.add_(delta * new / total)
        self.seen.fill_(total)


@dataclass
class Chunk:
    """Experience from ``T`` steps of ``N`` environments under one policy version.

    Time is the first axis and the environment the second. ``next_value``
    holds, for steps that ended an episode, the value to bootstrap from
    (zero after a true ending, the critic's value after a time limit) and
    NaN elsewhere; ``last_value`` is the critic's value after the final step.
    """

    obs: torch.Tensor  # (T, N, agents, obs)
    state: torch.Tensor  # (T, N, state)
    alive: torch.Tensor  # (T, N, agents)
    action: torch.Tensor  # (T, N, agents)
    logp: torch.Tensor  # (T, N, agents)
    reward: torch.Tensor  # (T, N)
    value: torch.Tensor  # (T, N)
    done: torch.Tensor  # (T, N)
    next_value: torch.Tensor  # (T, N)
    last_value: torch.Tensor  # (N,)
    episodes: list[dict[str, float]]
    version: int = 0

    @property
    def steps(self) -> int:
        return int(self.reward.numel())

    ARRAYS = (
        "obs", "state", "alive", "action", "logp", "reward", "value", "done", "next_value",
        "last_value",
    )  # fmt: skip

    def to_arrays(self) -> dict[str, Any]:
        out: dict[str, Any] = {name: getattr(self, name).numpy() for name in self.ARRAYS}
        out["episodes"] = np.array(json.dumps(self.episodes))
        out["version"] = np.array(self.version)
        return out

    @classmethod
    def from_arrays(cls, arrays: Any) -> Chunk:
        return cls(
            **{name: torch.as_tensor(np.asarray(arrays[name])) for name in cls.ARRAYS},
            episodes=json.loads(str(arrays["episodes"])),
            version=int(arrays["version"]),
        )


def make_envs(scenario: str | Path, n: int, backend: str, seed: int, workers: int = 1) -> Any:
    """Environments with the array interface the trainers use.

    ``process``: one environment per process (any scenario).
    ``serial``: ``n`` environments in this process (any scenario).
    ``batched``: all environments as arrays, over ``workers`` processes
    (localisation scenarios with closed-form propagation).
    """
    if backend == "process":
        return VectorEnv(scenario, n, seed)
    if backend == "serial":
        return SerialEnvs(scenario, n, seed)
    if backend == "batched":
        if workers <= 1:
            from marlin.batched import make_batched

            return make_batched(scenario, n, seed)
        from marlin.batched.shards import ShardedEnv

        return ShardedEnv(scenario, n, workers, seed)
    raise ValueError("backend is 'process', 'serial' or 'batched'")


def collect(
    net: ActorCritic, envs: Any, carry: tuple[torch.Tensor, ...], steps: int, version: int = 0
) -> tuple[Chunk, tuple[torch.Tensor, ...]]:
    """Act for ``steps`` steps from ``carry`` (the latest observation, alive mask and state)."""
    obs, alive, state = carry
    T, N, A = steps, obs.shape[0], obs.shape[1]
    b_obs = torch.zeros(T, N, A, obs.shape[2])
    b_state = torch.zeros(T, N, state.shape[1])
    b_alive, b_action, b_logp = (torch.zeros(T, N, A) for _ in range(3))
    b_reward, b_value, b_next, b_done = (torch.zeros(T, N) for _ in range(4))
    episodes: list[dict[str, float]] = []
    for t in range(T):
        with torch.no_grad():
            dist = net.policy(obs)
            action = dist.sample()
            b_logp[t], b_value[t] = dist.log_prob(action), net.value(obs, state)
        b_obs[t], b_state[t], b_alive[t], b_action[t] = obs, state, alive, action
        nxt, reward, done, out_of_time, final, summaries = envs.step(action.numpy())
        live = alive.sum(1).clamp(min=1.0)
        b_reward[t] = (torch.as_tensor(reward) * alive).sum(1) / live
        ended = torch.as_tensor(done)
        b_done[t] = ended
        b_next[t] = float("nan")
        if bool(ended.any()):
            with torch.no_grad():
                final_value = net.value(torch.as_tensor(final[0]), torch.as_tensor(final[2]))
            b_next[t] = torch.where(
                ended > 0, final_value * torch.as_tensor(out_of_time), b_next[t]
            )
        obs, alive, state = (torch.as_tensor(x) for x in nxt)
        episodes.extend(summaries)
    with torch.no_grad():
        last_value = net.value(obs, state)
    chunk = Chunk(
        b_obs, b_state, b_alive, b_action, b_logp, b_reward, b_value, b_done, b_next, last_value,
        episodes, version,
    )  # fmt: skip
    return chunk, (obs, alive, state)


def advantages(chunk: Chunk, gamma: float, gae_lambda: float) -> torch.Tensor:
    """Generalised advantage estimates for a chunk, shape (T, N)."""
    T, N = chunk.reward.shape
    advantage = torch.zeros(T, N)
    running = torch.zeros(N)
    for t in reversed(range(T)):
        following = chunk.last_value if t == T - 1 else chunk.value[t + 1]
        next_value = torch.where(torch.isnan(chunk.next_value[t]), following, chunk.next_value[t])
        delta = chunk.reward[t] + gamma * next_value - chunk.value[t]
        running = delta + gamma * gae_lambda * (1.0 - chunk.done[t]) * running
        advantage[t] = running
    return advantage


def settle(optimiser: torch.optim.Optimizer, cfg: MappoConfig, steps: int) -> None:
    """Set the learning rate for the update that follows ``steps`` steps of experience.

    At a constant rate every update still moves the policy, so the last one
    saved is a matter of chance. Lowering the rate to zero removes that.
    """
    share = (cfg.total_steps - steps) / cfg.settle_steps if cfg.settle_steps > 0 else 1.0
    for group in optimiser.param_groups:
        group["lr"] = cfg.learning_rate * min(max(share, 0.0), 1.0)


def update(
    net: ActorCritic, optimiser: torch.optim.Optimizer, chunks: list[Chunk], cfg: MappoConfig
) -> dict[str, float]:
    """One PPO update on the experience in ``chunks``."""
    flat: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("obs", "state", "alive", "action", "logp")
    }
    adv_parts, ret_parts = [], []
    for chunk in chunks:
        advantage = advantages(chunk, cfg.gamma, cfg.gae_lambda)
        adv_parts.append(advantage.reshape(-1))
        ret_parts.append((advantage + chunk.value).reshape(-1))
        for key, parts in flat.items():
            x = getattr(chunk, key)
            parts.append(x.reshape(-1, *x.shape[2:]))
    f = {key: torch.cat(parts) for key, parts in flat.items()}
    f_adv, f_ret = torch.cat(adv_parts), torch.cat(ret_parts)
    f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
    if float(net.seen) == 0.0:
        net.see(f["obs"], f["alive"], f["state"])
    losses: dict[str, float] = {}
    for _ in range(cfg.epochs):
        for index in torch.randperm(f_adv.numel()).split(cfg.minibatch_size):
            dist = net.policy(f["obs"][index])
            ratio = torch.exp(dist.log_prob(f["action"][index]) - f["logp"][index])
            adv = f_adv[index].unsqueeze(1)
            surrogate = torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
            mask = f["alive"][index]
            weight = mask.sum().clamp(min=1.0)
            policy_loss = -(surrogate * mask).sum() / weight
            entropy = (dist.entropy() * mask).sum() / weight
            value = net.value(f["obs"][index], f["state"][index])
            value_loss = 0.5 * ((value - f_ret[index]) ** 2).mean()
            loss = policy_loss + cfg.value_weight * value_loss - cfg.entropy * entropy
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            optimiser.step()
            losses = {
                "policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "entropy": entropy.item(),
            }
    # Statistics change only between updates, so the action probabilities
    # recorded while acting stay those of the policy being improved.
    net.see(f["obs"], f["alive"], f["state"])
    return losses


class Progress:
    """Writes ``progress.jsonl`` and ``policy.pt`` under a run directory."""

    def __init__(
        self, out: Path, net: ActorCritic, cfg: MappoConfig, header: dict[str, Any]
    ) -> None:
        self.out, self.net, self.cfg = out, net, cfg
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({**header, "mappo": asdict(cfg)}, indent=2))
        self.recent: deque[dict[str, float]] = deque(maxlen=1000)
        self.started, self.steps, self.episodes, self.updates = time.time(), 0, 0, 0

    def record(self, chunks: list[Chunk], losses: dict[str, float], **extra: float) -> None:
        self.updates += 1
        for chunk in chunks:
            self.steps += chunk.steps
            self.episodes += len(chunk.episodes)
            self.recent.extend(chunk.episodes)
        row: dict[str, Any] = {
            "update": self.updates,
            "steps": self.steps,
            "episodes": self.episodes,
            "steps_per_s": round(self.steps / (time.time() - self.started), 1),
            **losses,
            **extra,
        }
        if self.recent:
            for key in self.recent[-1]:
                values = [r[key] for r in self.recent if key in r]
                row[f"episode_{key}"] = float(np.mean(values))
        with (self.out / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if self.updates % self.cfg.checkpoint_every == 0:
            self.save()

    def save(self) -> Path:
        path = self.out / "policy.pt"
        torch.save(
            {"model": self.net.state_dict(), "steps": self.steps, "config": asdict(self.cfg)}, path
        )
        return path


def train(
    scenario: str | Path,
    out: str | Path,
    config: MappoConfig | None = None,
    backend: str = "process",
    workers: int = 1,
    start: str | Path | None = None,
) -> Path:
    """Train on a scenario; writes ``progress.jsonl`` and ``policy.pt`` under ``out``.

    With ``start``, the network begins from that saved policy (trained on
    a scenario with the same observation and action sizes) rather than
    from random weights.

    Acting and learning alternate in one loop. See :func:`make_envs` for
    the backends, and :mod:`marlin.train.distributed` for training with
    actors that run apart from the learner.
    """
    cfg = config or MappoConfig()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    envs = make_envs(scenario, cfg.n_envs, backend, cfg.seed, workers)
    net = ActorCritic(envs.obs_size, envs.n_agents, envs.state_size, envs.n_actions, cfg.hidden)
    if start is not None:
        net.load_state_dict(torch.load(start, weights_only=False)["model"])
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, eps=1e-5)
    header = {"scenario": str(scenario), "backend": backend, "workers": workers}
    progress = Progress(Path(out), net, cfg, header)
    carry = tuple(torch.as_tensor(x) for x in envs.observe())
    try:
        for _ in range(max(cfg.total_steps // (cfg.rollout_steps * cfg.n_envs), 1)):
            settle(optimiser, cfg, progress.steps)
            chunk, carry = collect(net, envs, carry, cfg.rollout_steps)
            progress.record([chunk], update(net, optimiser, [chunk], cfg))
    finally:
        envs.close()
    return progress.save()
