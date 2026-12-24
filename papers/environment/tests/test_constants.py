"""Tests for the cited-constants module and the PARAMETERS.md audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from marlin import constants


class TestConstantProvenance:
    def test_every_constant_has_unit_description_source(self):
        for name, c in constants.iter_constants():
            assert c.unit, f"{name} missing unit"
            assert len(c.description) > 10, f"{name} missing description"
            assert len(c.source) > 10, f"{name} missing source"

    def test_unverified_constants_are_flagged_not_cited(self):
        # The Wenz jitter is an assumed value and must stay flagged; the
        # parametric Wenz coefficients are the published fit of Stojanovic and
        # Preisig (2009) after Coates (1989) since 2026-09-16 and carry that source.
        assert constants.WENZ_DEFAULT_JITTER_STD.needs_review
        for name in (
            "WENZ_SHIPPING_LEVEL",
            "WENZ_WIND_LEVEL",
            "WENZ_TURBULENCE_LEVEL",
            "WENZ_THERMAL_LEVEL",
        ):
            c = getattr(constants, name)
            assert "Stojanovic" in c.source and not c.needs_review, name

    def test_known_citations_present(self):
        assert "Munk (1974)" in constants.MUNK_PERTURBATION_EPSILON.source
        assert "McKenna" in constants.DEFAULT_SOURCE_LEVEL.source
        assert "Urick" in constants.SPHERICAL_SPREADING_COEFF.source

    def test_norm_bounds_cover_observation_keys(self):
        expected = {
            "position_xy",
            "position_z",
            "orientation",
            "velocity",
            "battery",
            "snr",
            "source_level",
            "frequency",
            "sound_speed",
        }
        assert expected == set(constants.NORM_BOUNDS)
        for key, bound in constants.NORM_BOUNDS.items():
            assert bound.hi > bound.lo, key
            assert bound.unit, key
            assert bound.source, key

    def test_norm_ranges_view_matches_bounds(self):
        from marlin.observation.components import NORM_RANGES

        for key, bound in constants.NORM_BOUNDS.items():
            assert NORM_RANGES[key] == bound.bounds


class TestParametersDoc:
    def test_markdown_renders_all_constants(self):
        md = constants.as_markdown()
        for name, _ in constants.iter_constants():
            assert f"`{name}`" in md
        for key in constants.NORM_BOUNDS:
            assert f"`{key}`" in md

    def test_parameters_md_in_sync(self):
        """PARAMETERS.md must be regenerated whenever constants change."""
        doc = Path(__file__).resolve().parents[1] / "PARAMETERS.md"
        if not doc.exists():
            pytest.fail(
                "PARAMETERS.md missing — generate with "
                "`python -m marlin.constants > PARAMETERS.md`"
            )
        assert doc.read_text().rstrip("\n") == constants.as_markdown().rstrip("\n"), (
            "PARAMETERS.md is stale — regenerate with `python -m marlin.constants > PARAMETERS.md`"
        )
