"""Baseline (non-RL) policies for benchmarking MARLIN agents.

All policies share the same interface::

    policy = OraclePolicy(env)
    obs, info = env.reset()
    action = policy.act(obs)

or by registry name::

    from marlin.baselines import create_baseline
    policy = create_baseline("sector_search", env, radius_m=8000.0)

Available policies
------------------
OraclePolicy
    Privileged greedy straight-line-to-source bearing (kinematic upper
    bound).
GreedyPdPolicy
    Privileged myopic detection-probability maximiser through the rapid
    evaluator (Stone 1975/1989; Koopman 1980) — acoustics-aware oracle.
RandomPolicy
    Uniformly samples the discrete action space each step.
TransitPolicy
    Straight-line transit on the heading held at reset.
LawnmowerPolicy
    Boustrophedon parallel-sweep scan across the domain (IAMSAR
    parallel-track family).
ExpandingSquarePolicy
    IAMSAR expanding-square (SS) datum search.
SectorSearchPolicy
    IAMSAR sector (VS) datum search.
BarrierPatrolPolicy
    Back-and-forth barrier-line patrol (Washburn 2002; Koopman 1980) —
    transit-detection doctrine reference.
SpiralPolicy
    Expanding outward spiral from the platform's starting position.
GradientPolicy / LawnmowerGradientPolicy
    SNR-gradient ascent, and lawnmower-then-gradient hybrid.
"""

from marlin.baselines.patterns import (
    BarrierPatrolPolicy,
    ExpandingSquarePolicy,
    GreedyPdPolicy,
    SectorSearchPolicy,
    SpiralPolicy,
    WaypointPatternPolicy,
    create_baseline,
)
from marlin.baselines.policies import (
    BasePolicy,
    GradientPolicy,
    LawnmowerGradientPolicy,
    LawnmowerPolicy,
    OraclePolicy,
    RandomPolicy,
    TransitPolicy,
    env_platform_xy,
    env_source_xy,
    evaluate_policy,
)

__all__ = [
    "BasePolicy",
    "WaypointPatternPolicy",
    "OraclePolicy",
    "GreedyPdPolicy",
    "RandomPolicy",
    "TransitPolicy",
    "LawnmowerPolicy",
    "ExpandingSquarePolicy",
    "SectorSearchPolicy",
    "BarrierPatrolPolicy",
    "GradientPolicy",
    "LawnmowerGradientPolicy",
    "SpiralPolicy",
    "create_baseline",
    "evaluate_policy",
    "env_platform_xy",
    "env_source_xy",
]
