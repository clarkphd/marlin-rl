"""Integrity of the published Paper-A model bundle.

Regression guard for the v1 packaging fault: the bundle shipped stale
19-dim fixed-start checkpoints (from ``results/``) while the paper's
20-dim random-start runs lived on the external SSD — discoverable only
at ``predict()`` time. These tests pin: (1) every published checkpoint
is loadable and matches the observation/action spaces of the environment
built from the bundled-declared config, and (2) the manifest's SHA-256
hashes match the files on disk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

PAPER_A = Path(__file__).resolve().parents[1] / "experiments" / "paper_a"
BUNDLE = PAPER_A / "published_models" / "paper_a_marlin3_v1"

# The manifest (metadata.json) is tracked in git; the checkpoint
# binaries are gitignored (*.zip) and distributed out-of-band, so on a
# fresh clone only the manifest exists — skip rather than fail there.
pytestmark = pytest.mark.skipif(
    not (BUNDLE / "metadata.json").exists()
    or not any(BUNDLE.glob("*.zip")),
    reason="published model bundle binaries not present (gitignored)",
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.slow
def test_every_published_model_matches_declared_env():
    sb3 = pytest.importorskip("stable_baselines3")

    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    manifest = json.loads((BUNDLE / "metadata.json").read_text())
    assert manifest["models"], "bundle manifest lists no models"

    env = MarlinEnv(load_config(PAPER_A / "env_config.json"))
    env_obs, env_act = env.observation_space, env.action_space
    env.close()

    for entry in manifest["models"]:
        model = sb3.PPO.load(BUNDLE / entry["model_file"], device="cpu")
        assert model.observation_space.shape == env_obs.shape, (
            f"{entry['model_file']}: obs {model.observation_space.shape} "
            f"!= env {env_obs.shape} — stale checkpoint set?"
        )
        assert model.action_space == env_act, entry["model_file"]


@pytest.mark.slow
def test_manifest_hashes_match_files():
    manifest = json.loads((BUNDLE / "metadata.json").read_text())
    for entry in manifest["models"]:
        path = BUNDLE / entry["model_file"]
        assert path.exists(), path
        assert _sha256(path) == entry["model_sha256"], (
            f"{entry['model_file']} does not match its manifest SHA-256"
        )
