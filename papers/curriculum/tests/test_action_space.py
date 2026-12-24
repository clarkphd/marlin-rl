"""Tests for the discrete 3-DOF action space (paper §IV-E).

Regression context: dive_angles_deg was previously interpreted as a
signed list *and* mirrored by magnitude, so Paper-B style configs
([-9, -6, -3, 0, 3, 6, 9]) silently produced 240 actions, over half of
them duplicates. Angles are now canonicalised by distinct non-zero
magnitude before mirroring.
"""

from __future__ import annotations

import numpy as np

from marlin.config.schema import MovementConfig
from marlin.entities.movement import Discrete3D


def n_unique_actions(model: Discrete3D) -> int:
    table = np.array([model.action_to_motion(i) for i in range(model.n_actions)])
    return len(np.unique(np.round(table, 9), axis=0))


class TestDiveAngleCanonicalisation:
    def test_paper_formula_default(self):
        """Default {3,6,9} magnitudes → n_d (1 + 2 n_φ) = 16×7 = 112."""
        model = Discrete3D(n_directions=16)
        assert model.n_actions == 112
        assert n_unique_actions(model) == 112

    def test_signed_list_equivalent_to_magnitudes(self):
        """Paper-B style signed list collapses to the same 112 actions."""
        signed = Discrete3D(16, [-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0])
        mags = Discrete3D(16, [3.0, 6.0, 9.0])
        assert signed.n_actions == mags.n_actions == 112
        for i in range(112):
            np.testing.assert_allclose(
                signed.action_to_motion(i), mags.action_to_motion(i)
            )

    def test_zero_and_duplicates_do_not_alias(self):
        """Zeros and ± duplicates never create duplicate actions."""
        model = Discrete3D(8, [0.0, 10.0, -10.0, 10.0])
        assert model.n_actions == 8 * 3  # level + dive(10) + climb(10)
        assert n_unique_actions(model) == model.n_actions

    def test_old_schema_default_no_longer_aliases(self):
        """The pre-3.1 schema default [-10, 0, 10] now gives 3 distinct
        motions per heading instead of 7 aliased ones."""
        model = Discrete3D(16, [-10.0, 0.0, 10.0])
        assert model.n_actions == 48
        assert n_unique_actions(model) == 48

    def test_schema_default_matches_paper(self):
        assert MovementConfig().dive_angles_deg == [3.0, 6.0, 9.0]

    def test_climb_and_dive_symmetric(self):
        model = Discrete3D(4, [10.0])
        table = np.array([model.action_to_motion(i) for i in range(model.n_actions)])
        dz = table[:, 2]
        assert np.isclose(dz.sum(), 0.0)  # symmetric up/down options
        assert (dz > 0).sum() == (dz < 0).sum() == 4
