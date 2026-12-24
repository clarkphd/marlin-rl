# Reward Design

MARLIN provides several reward functions with different trade-offs
between simplicity and guidance.

## Built-in Rewards

The legacy rewards below are selected by `reward.type` and read their
parameters from the `reward` block: `detection_reward` (default 1.0),
`step_penalty`, `terminal_bonus`, `out_of_bounds_penalty` and
`proximity_scale` (all default 0). The structured `reward.components` list
(see the README) is the recommended way to build a new reward; every term
is then logged per step in `info["reward_components"]`.

### Detection Only (`detection`, the default)

$$R_t = R_{\text{step}} + \begin{cases} R_{\text{detect}} & \text{if detected} \\ 0 & \text{otherwise} \end{cases}$$

Sparse signal — with the defaults the agent receives +1 on each step with a
positive acoustic detection and nothing otherwise.

### Detection + Navigation (`navigation`, alias `detect_with_terminal_bonus`)

A composite reward with five components:

$$R_t = R_{\text{step}} + R_{\text{detect}} + R_{\text{prox}} + R_{\text{term}} + R_{\text{oob}}$$

| Component | Config field | Default | Description |
|-----------|--------------|---------|-------------|
| $R_{\text{step}}$ | `step_penalty` | 0 | Per-step term (negative to reward speed) |
| $R_{\text{detect}}$ | `detection_reward` | 1.0 | Bonus for positive detection |
| $R_{\text{prox}}$ | `proximity_scale` | 0 | `proximity_scale × (1 − range / x_size)` |
| $R_{\text{term}}$ | `terminal_bonus` | 0 | Bonus for reaching the source |
| $R_{\text{oob}}$ | `out_of_bounds_penalty` | 0 | Penalty for leaving the domain |

The configurations of the system paper use this reward with `step_penalty` −1,
`detection_reward` 1 and `terminal_bonus` 1000.

### Fisher Information (`fisher`)

$$R_t = -0.05 + \log_{10}(\mathcal{I}_F + \epsilon) + R_{\text{detect}} + R_{\text{term}} + R_{\text{oob}}$$

Rewards the agent for taking measurements that are informative about
where the source is, rather than for proximity. The reading is modelled as
the SNR at the platform plus Gaussian measurement noise of standard
deviation $\sigma$ = 5 dB, so the Fisher information it carries about the
relative position of platform and source is

$$\mathcal{I}_F = \frac{1}{\sigma^2} \sum_{i \in \{x, y, z\}} \left( \frac{\partial\,\mathrm{SNR}}{\partial x_i} \right)^2 ,$$

with the gradient taken by central finite differences of half-step
$h$ = 200 m about the platform, through the configured propagation model.
A reading below the detector threshold carries no information and gives
zero. The environment writes the value to `info["fisher_information"]`
on every step, but only when the configured reward uses it: it costs up to
six further propagation-loss evaluations per step, which are table lookups
in the Spherical and Range-independent settings and full
parabolic-equation solves in the Range-dependent setting.

The constants of the legacy `fisher` reward are fixed in
`FisherInformationReward` (detection +1, terminal +10, out of bounds −5);
the `reward` block fields are not read. As a structured component the term
is `{"type": "fisher_information", "params": {"scale": 1.0}}`, with optional
`step_m` and `noise_std_db` parameters overriding $h$ and $\sigma$
(`src/marlin/reward/fisher.py`).

### Terminal Only (`terminal`)

$$R_t = \begin{cases} R_{\text{term}} & \text{if source reached} \\ R_{\text{oob}} & \text{if out of bounds} \\ R_{\text{step}} & \text{otherwise} \end{cases}$$

Reward at the end of the episode (`terminal_bonus`, `out_of_bounds_penalty`),
with `step_penalty` on every other step.  Requires long-horizon credit
assignment but avoids reward-shaping bias.

### Step Penalty (`step_penalty`)

`step_penalty` on every step plus the `detection_reward`, `terminal_bonus`
and `out_of_bounds_penalty` terms when they apply — a minimum-time reward
when the other terms are zero.

## Reward Shaping Tips

1. **Start with `navigation`** — the composite reward provides
   enough gradient for initial learning
2. **Reduce `step_penalty`** if the agent learns to terminate early
   without exploring
3. **Increase `proximity_scale`** for harder environments (longer ranges,
   weaker source)
4. **Switch to `fisher`** once the agent can navigate — it encourages
   more sophisticated sensing behaviour
5. **Use curriculum learning** to progressively make the reward sparser

## Custom Rewards

Extend `RewardFunction` and register a builder with the reward registry:

```python
from marlin.registry import REWARD_FUNCTIONS
from marlin.reward.rewards import RewardFunction

class MyReward(RewardFunction):
    def compute(self, state, info) -> float:
        ...

REWARD_FUNCTIONS.register("my_reward", lambda config: MyReward())
```

then select it with `{"reward": {"type": "my_reward"}}`.
