"""Teach a tracker-free network from a policy that has a tracker.

Reinforcement alone did not teach a tracker-free network the realistic
deep-water task: it has to work out, from detections that come and go with
range, both where the source may be and where to look next. Here a
policy trained with a particle tracker shows it. The tracker-free network
flies the vehicles; at every step the teacher, shadowing it with its tracker
on the same measurements, names the action it would take and its tracker's
estimate. The network is fitted to both. Early on the teacher's actions are
flown in a falling share of the environments, so the network first sees
episodes that go well; afterwards it flies alone and is corrected where
its own mistakes take it.

The result is a policy for the tracker-free scenario: at sea it has its
inputs and its memory, and no tracker.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from marlin.train.mappo import MappoConfig, Progress, settle
from marlin.train.recurrent import RecurrentActorCritic, fresh_score


def train_taught(
    scenario: str | Path,
    teacher_scenario: str | Path,
    teacher_policy: str | Path,
    out: str | Path,
    config: MappoConfig | None = None,
    workers: int = 1,
    start: str | Path | None = None,
    teacher_flies_steps: int = 3_000_000,
    estimate_weight: float = 1.0,
    fresh_every: int = 30,
    fresh_episodes: int = 256,
) -> Path:
    """Fit a recurrent network to the teacher's actions and its tracker's estimate.

    For the first ``teacher_flies_steps`` environment steps the teacher's
    action replaces the network's in a share of the environments that falls
    from all to none. Writes the files ``train`` writes; ``fresh_success``
    in ``progress.jsonl`` is the network alone on new episodes of ``scenario``.
    """
    from marlin.batched import make_batched
    from marlin.batched.taught import TaughtShards

    cfg = config or MappoConfig()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    envs = TaughtShards(scenario, teacher_scenario, teacher_policy, cfg.n_envs, workers, cfg.seed)
    A, N, T, H = envs.n_agents, cfg.n_envs, cfg.rollout_steps, cfg.hidden
    net = RecurrentActorCritic(envs.obs_size, A, envs.state_size, envs.n_actions, H)
    if start is not None:
        net.load_state_dict(torch.load(start, weights_only=True)["model"])
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, eps=1e-5)
    header = {"scenario": str(scenario), "backend": "batched", "workers": workers}
    header["network"] = "recurrent, estimate and transmit heads"
    header["teacher"] = f"{teacher_policy} on {teacher_scenario}"
    progress = Progress(Path(out), net, cfg, header)  # type: ignore[arg-type]
    seen, (told, where_told) = envs.observe()
    obs = torch.as_tensor(seen[0])
    net.see(obs)
    memory = torch.zeros(N, A, H)
    done_steps = 0
    update = 0
    fresh: dict[str, float] = {}
    scorer: Any = None
    try:
        for _ in range(max(cfg.total_steps // (T * N), 1)):
            settle(optimiser, cfg, progress.steps)
            b_obs = torch.zeros(T, N, A, envs.obs_size)
            b_told = torch.zeros(T, N, A, dtype=torch.long)
            b_where = torch.zeros(T, N, A, 2)
            b_done = torch.zeros(T, N)
            start_memory = memory.clone()
            share = max(1.0 - done_steps / max(teacher_flies_steps, 1), 0.0)
            teacher_flies = torch.rand(N) < share
            episodes: list[dict[str, float]] = []
            for t in range(T):
                lesson = torch.as_tensor(told)
                with torch.no_grad():
                    memory = net.remember(obs, memory)
                    heading, transmit, where, _ = net.heads(memory)
                    h = torch.where(teacher_flies[:, None], lesson, heading.sample())
                    x = transmit.sample()
                b_obs[t], b_told[t], b_where[t] = obs, lesson, torch.as_tensor(where_told)
                action = torch.cat([h.unsqueeze(-1).float(), x.unsqueeze(-1), where], dim=-1)
                stepped, (told, where_told) = envs.step(action.numpy())
                nxt, _, done, _, _, summaries = stepped
                ended = torch.as_tensor(done)
                b_done[t] = ended
                memory = memory * (1.0 - ended)[:, None, None]
                obs = torch.as_tensor(nxt[0])
                episodes.extend(summaries)
            done_steps += T * N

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
                    heading, _, where, log_sigma = net.heads(torch.stack(features))
                    wanted = b_told[:, index]
                    imitation = -heading.log_prob(wanted).mean()
                    miss = (where - b_where[:, index]) / torch.exp(log_sigma)
                    estimate_loss = (0.5 * miss**2 + log_sigma).mean()
                    loss = imitation + estimate_weight * estimate_loss
                    optimiser.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                    optimiser.step()
                    agree = (heading.probs.argmax(-1) == wanted).float().mean()
                    losses = {
                        "imitation_loss": imitation.item(),
                        "estimate_loss": estimate_loss.item(),
                        "agreement": agree.item(),
                        "teacher_share": share,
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
