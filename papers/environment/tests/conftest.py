"""Shared fixtures for the MARLIN test suite."""

from __future__ import annotations

import numpy as np
import pytest

from marlin.config.defaults import DEFAULT_ENV_CONFIG
from marlin.config.schema import MarlinConfig


@pytest.fixture
def default_config() -> MarlinConfig:
    """A valid default ``MarlinConfig``."""
    return MarlinConfig(**DEFAULT_ENV_CONFIG)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)
