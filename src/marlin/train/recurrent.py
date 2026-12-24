"""Training without a tracker: the network localises, steers and chooses when to transmit.

For scenarios whose agents carry a ``policy_estimate``. Each agent's
network reads only what its vehicle senses and receives, keeps a memory in
a recurrent layer, and has three outputs:

* a heading (one of the action set);
* whether to transmit its measurement and estimate this step;
* where it thinks the target is, with an uncertainty.

The heading and the transmit choice are trained by proximal policy
optimisation on the task's reward, which is paid on the network's own
estimate. The estimate is trained by regression on the true target
position. The true position is used in training only, as the centralised
critic's state is; at sea the network has its inputs and its memory.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn

from marlin.config.scenario import load_scenario
from marlin.train.mappo import MappoConfig, Progress, _mlp, settle


class RecurrentActorCritic(nn.Module):
    def __init__(
        self,
        obs_size: int,
        n_agents: int,
        state_size: int,
        n_actions: int,
        hidden: int,
        deep_estimate: bool = True,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.encoder = nn.Sequential(nn.Linear(obs_size, hidden), nn.Tanh())
        self.memory = nn.GRUCell(hidden, hidden)
        self.heading = nn.Linear(hidden, n_actions)
        self.transmit = nn.Linear(hidden, 1)
        # Mean (x, y) and log standard deviation (x, y). A single layer could not place
        # the target much closer than 400 m; policies saved before 13 Dec 2026 have one.
        self.estimate: nn.Module = (
            _mlp(hidden, hidden, 4, 1.0) if deep_estimate else nn.Linear(hidden, 4)
        )
        self.critic = _mlp(hidden * n_agents + state_size, hidden, 1, 1.0)
        nn.init.orthogonal_(self.heading.weight, 0.01)
        nn.init.orthogonal_(self.transmit.weight, 0.01)
        self.obs_mean: torch.Tensor
        self.obs_var: torch.Tensor
        self.seen: torch.Tensor
        self.register_buffer("obs_mean", torch.zeros(obs_size))
        self.register_buffer("obs_var", torch.ones(obs_size))
        self.register_buffer("seen", torch.zeros(()))

    def remember(self, obs: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """New memory (B, agents, hidden) from observations (B, agents, obs)."""
        scaled = ((obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-6)).clamp(-10.0, 10.0)
        flat = self.memory(self.encoder(scaled).flatten(0, 1), memory.flatten(0, 1))
        return flat.view(memory.shape)

    def heads(self, memory: torch.Tensor) -> tuple[Any, Any, torch.Tensor, torch.Tensor]:
        """Heading and transmit distributions, and the estimate's mean and log deviation."""
        heading = torch.distributions.Categorical(logits=self.heading(memory))
        transmit = torch.distributions.Bernoulli(logits=self.transmit(memory).squeeze(-1))
        estimate = self.estimate(memory)
        return heading, transmit, torch.sigmoid(estimate[..., :2]), estimate[..., 2:].clamp(-7, 1)

    def value(self, memory: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([memory.detach().flatten(-2), state], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def see(self, obs: torch.Tensor) -> None:
        rows = obs.reshape(-1, obs.shape[-1])
        old, new = float(self.seen), float(rows.shape[0])
        total = old + new
        mean, var = rows.mean(0), rows.var(0, unbiased=False)
        delta = mean - self.obs_mean
        self.obs_var.copy_((self.obs_var * old + var * new + delta**2 * old * new / total) / total)
        self.obs_mean.add_(delta * new / total)
        self.seen.fill_(total)


def _target_columns(scenario: str | Path) -> tuple[int, int]:
    """Where the first target's x and y sit in the environment's global state."""
    from marlin.batched.localisation import BatchedLocalisation

    probe = BatchedLocalisation(scenario, 1, 0)
    if not probe.learned:
        raise ValueError("this trainer is for scenarios whose agents carry a 'policy_estimate'")
    column = 3 * probe.targets[0]
    return column, column + 2


def train_recurrent(
    scenario: str | Path,
    out: str | Path,
    config: MappoConfig | None = None,
    workers: int = 1,
    estimate_weight: float = 1.0,
    start: str | Path | None = None,
    fresh_every: int = 30,
    fresh_episodes: int = 256,
) -> Path:
    """Train on a tracker-free localisation scenario; writes the same files as ``train``.

    With ``start``, the network begins from that saved policy.
    Every ``fresh_every`` updates the network is scored on ``fresh_episodes`` new
    episodes with learning paused (``fresh_success`` in ``progress.jsonl``).

    The estimate is fitted to the true target position, which a vehicle
    never has. Fitting it on episodes that are still running would let the
    network memorise where their targets are and act on that in the steps
    that follow, so each batch of experience is held back until every
    episode in it has ended, and only then used for the estimate.
    """
    from marlin.batched import make_batched
    from marlin.train.mappo import make_envs

    cfg = config or MappoConfig()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    first, last = _target_columns(scenario)
    max_steps = load_scenario(scenario).task.get("max_steps")
    if max_steps is None:
        raise ValueError("tracker-free training needs a task with max_steps")
    held: deque[tuple[torch.Tensor, ...]] = deque(
        maxlen=math.ceil(int(max_steps) / cfg.rollout_steps) + 2
    )
    envs = make_envs(scenario, cfg.n_envs, "batched", cfg.seed, workers)
    A, N, T, H = envs.n_agents, cfg.n_envs, cfg.rollout_steps, cfg.hidden
    net = RecurrentActorCritic(envs.obs_size, A, envs.state_size, envs.n_actions, H)
    if start is not None:
        # A policy saved with the single-layer estimate keeps everything but that layer.
        saved = torch.load(start, weights_only=False)["model"]
        own = net.state_dict()
        kept = {k: v for k, v in saved.items() if k in own and v.shape == own[k].shape}
        # Observation terms added at the end of the list keep the saved policy usable:
        # the inputs it knew stay where they were, and the new ones start with no weight.
        for key in ("encoder.0.weight", "obs_mean", "obs_var"):
            old, new = saved.get(key), own[key]
            if old is not None and old.shape != new.shape and old.shape[-1] < new.shape[-1]:
                wider = torch.zeros_like(new) if key != "obs_var" else torch.ones_like(new)
                wider[..., : old.shape[-1]] = old
                kept[key] = wider
        net.load_state_dict(kept, strict=False)
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, eps=1e-5)
    header = {"scenario": str(scenario), "backend": "batched", "workers": workers}
    header["network"] = "recurrent, estimate and transmit heads"
    progress = Progress(Path(out), net, cfg, header)  # type: ignore[arg-type]
    obs, _, state = (torch.as_tensor(x) for x in envs.observe())
    net.see(obs)
    memory = torch.zeros(N, A, H)
    update = 0
    fresh: dict[str, float] = {}
    scorer: Any = None
    try:
        for _ in range(max(cfg.total_steps // (T * N), 1)):
            settle(optimiser, cfg, progress.steps)
            b_obs = torch.zeros(T, N, A, envs.obs_size)
            b_state = torch.zeros(T, N, envs.state_size)
            b_heading, b_transmit, b_logp = (torch.zeros(T, N, A) for _ in range(3))
            b_reward, b_value, b_next, b_done = (torch.zeros(T, N) for _ in range(4))
            start_memory = memory.clone()
            episodes: list[dict[str, float]] = []
            for t in range(T):
                with torch.no_grad():
                    memory = net.remember(obs, memory)
                    heading, transmit, where, _ = net.heads(memory)
                    h, x = heading.sample(), transmit.sample()
                    b_logp[t] = heading.log_prob(h) + transmit.log_prob(x)
                    b_value[t] = net.value(memory, state)
                b_obs[t], b_state[t], b_heading[t], b_transmit[t] = obs, state, h, x
                action = torch.cat([h.unsqueeze(-1).float(), x.unsqueeze(-1), where], dim=-1)
                nxt, reward, done, out_of_time, final, summaries = envs.step(action.numpy())
                b_reward[t] = torch.as_tensor(reward).mean(1)
                ended = torch.as_tensor(done)
                b_done[t] = ended
                b_next[t] = float("nan")
                if bool(ended.any()):
                    with torch.no_grad():
                        after = net.remember(torch.as_tensor(final[0]), memory)
                        final_value = net.value(after, torch.as_tensor(final[2]))
                    b_next[t] = torch.where(
                        ended > 0, final_value * torch.as_tensor(out_of_time), b_next[t]
                    )
                    memory = memory * (1.0 - ended)[:, None, None]
                obs, _, state = (torch.as_tensor(x) for x in nxt)
                episodes.extend(summaries)
            with torch.no_grad():
                last_value = net.value(net.remember(obs, memory), state)

            advantage = torch.zeros(T, N)
            running = torch.zeros(N)
            for t in reversed(range(T)):
                following = last_value if t == T - 1 else b_value[t + 1]
                next_value = torch.where(torch.isnan(b_next[t]), following, b_next[t])
                delta = b_reward[t] + cfg.gamma * next_value - b_value[t]
                running = delta + cfg.gamma * cfg.gae_lambda * (1.0 - b_done[t]) * running
                advantage[t] = running
            returns = advantage + b_value
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            # Experience waits here until all its episodes are over; the oldest is then
            # safe to fit the estimate on.
            held.append((b_obs, b_done, start_memory, b_state[:, :, first:last]))
            ready = held[0] if len(held) == held.maxlen else None

            losses: dict[str, float] = {}
            per_batch = max(cfg.minibatch_size // T, 1)
            for _ in range(cfg.epochs):
                for index in torch.randperm(N).split(per_batch):
                    carried = start_memory[index]
                    features = []
                    for t in range(T):
                        carried = net.remember(b_obs[t, index], carried)
                        features.append(carried)
                        carried = carried * (1.0 - b_done[t, index])[:, None, None]
                    memory_t = torch.stack(features)  # (T, B, A, H)
                    heading, transmit, where, log_sigma = net.heads(memory_t)
                    logp = heading.log_prob(b_heading[:, index]) + transmit.log_prob(
                        b_transmit[:, index]
                    )
                    ratio = torch.exp(logp - b_logp[:, index])
                    adv = advantage[:, index].unsqueeze(-1)
                    surrogate = torch.min(
                        ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
                    )
                    policy_loss = -surrogate.mean()
                    entropy = (heading.entropy() + transmit.entropy()).mean()
                    value = net.value(memory_t, b_state[:, index])
                    value_loss = 0.5 * ((value - returns[:, index]) ** 2).mean()
                    estimate_loss = torch.zeros(())
                    if ready is not None:
                        old_obs, old_done, old_memory, truth = ready
                        carried = old_memory[index]
                        features = []
                        for t in range(T):
                            carried = net.remember(old_obs[t, index], carried)
                            features.append(carried)
                            carried = carried * (1.0 - old_done[t, index])[:, None, None]
                        _, _, where, log_sigma = net.heads(torch.stack(features))
                        miss = (where - truth[:, index].unsqueeze(2)) / torch.exp(log_sigma)
                        estimate_loss = (0.5 * miss**2 + log_sigma).mean()
                    loss = (
                        policy_loss
                        + cfg.value_weight * value_loss
                        - cfg.entropy * entropy
                        + estimate_weight * estimate_loss
                    )
                    optimiser.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                    optimiser.step()
                    losses = {
                        "policy_loss": policy_loss.item(),
                        "value_loss": value_loss.item(),
                        "entropy": entropy.item(),
                        "estimate_loss": estimate_loss.item(),
                    }
            net.see(b_obs)
            update += 1
            if fresh_every and update % fresh_every == 0:
                if scorer is None:
                    scorer = make_batched(scenario, fresh_episodes, cfg.seed + 100_000)
                fresh = fresh_score(net, scorer, cfg.seed + 100_000 + update)
            progress.record([SimpleNamespace(steps=T * N, episodes=episodes)], losses, **fresh)  # type: ignore[list-item]
    finally:
        envs.close()
    return progress.save()


def fresh_score(net: Any, env: Any, seed: int) -> dict[str, float]:
    """Score the network as it stands on new episodes, one per environment copy.

    The running averages in ``progress.jsonl`` come from episodes during which
    the network was being updated, and they can sit far above what the same
    weights score once learning stops. This is the figure to trust.
    """
    # The same copies are used each time (their sound fields are costly to build),
    # restarted on new draws.
    episodes = env.n
    env.rng = np.random.default_rng(seed)
    env._reset(np.ones(episodes, dtype=bool))
    memory = torch.zeros(episodes, env.A, net.hidden)
    first: list[dict[str, float] | None] = [None] * episodes
    while any(row is None for row in first):
        with torch.no_grad():
            memory = net.remember(torch.as_tensor(env.observe()[0]), memory)
            heading, transmit, where, _ = net.heads(memory)
            h, x = heading.sample(), transmit.sample()
        action = torch.cat([h.unsqueeze(-1).float(), x.unsqueeze(-1), where], dim=-1)
        _, _, done, _, _, summaries = env.step(action.numpy())
        for b, summary in zip(np.flatnonzero(done), summaries, strict=True):
            if first[b] is None:
                first[b] = summary
        memory = memory * (1.0 - torch.as_tensor(done, dtype=torch.float32))[:, None, None]
    rows = [row for row in first if row is not None]
    return {
        "fresh_success": float(np.mean([row["success"] for row in rows])),
        "fresh_localisation_error_m": float(np.mean([row["localisation_error_m"] for row in rows])),
    }


def recurrent_policy(path: str | Path, greedy: bool = True) -> Any:
    """A saved tracker-free policy as a callable on the batched environment."""
    saved = torch.load(Path(path), weights_only=True)
    hidden = int(saved["config"]["hidden"])
    net: Any = None
    memory: Any = None

    def act(env: Any) -> Any:
        nonlocal net, memory
        if net is None:
            net = RecurrentActorCritic(
                env.obs_size,
                env.A,
                env.state_size,
                env.n_actions,
                hidden,
                deep_estimate="estimate.weight" not in saved["model"],
            )
            net.load_state_dict(saved["model"])
            memory = torch.zeros(env.n, env.A, hidden)
        fresh = torch.as_tensor(env.step_count == 0)
        memory = memory * (~fresh)[:, None, None]
        with torch.no_grad():
            memory = net.remember(torch.as_tensor(env.observe()[0]), memory)
            heading, transmit, where, _ = net.heads(memory)
            h = heading.probs.argmax(-1) if greedy else heading.sample()
            x = (transmit.probs > 0.5).float() if greedy else transmit.sample()
        return torch.cat([h.unsqueeze(-1).float(), x.unsqueeze(-1), where], dim=-1).numpy()

    return act
