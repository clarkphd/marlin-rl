"""Hand-written policies to compare trained ones against, and the comparison itself."""

from marlin.baselines.batched import (
    POLICIES,
    evaluate,
    hand_over,
    named_policy,
    trained_policy,
)

__all__ = ["POLICIES", "evaluate", "hand_over", "named_policy", "trained_policy"]
