"""Learning interfaces: PettingZoo for many agents, Gymnasium for one."""

from marlin.envs.parallel import MarlinParallelEnv
from marlin.envs.single import MarlinEnv

__all__ = ["MarlinEnv", "MarlinParallelEnv"]
