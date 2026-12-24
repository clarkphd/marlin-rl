"""Requirement: Per-stage entropy coefficient (curriculum-training spec)."""

from types import SimpleNamespace

from marlin.config.schema import CurriculumStageConfig
from marlin.training.curriculum import CurriculumStage, _stage_ent_coef


class TestPerStageEntropyCoefficient:
    def test_stage_config_carries_an_optional_coefficient(self):
        assert CurriculumStageConfig(name="S3").ent_coef is None
        assert CurriculumStageConfig(name="S1", ent_coef=0.01).ent_coef == 0.01
        assert CurriculumStage(name="S1", ent_coef=0.01).ent_coef == 0.01

    def test_a_warm_up_coefficient_applies_to_its_stage_and_reverts_afterwards(self):
        hp = SimpleNamespace(ent_coef=0.00184)
        s1 = CurriculumStage(name="S1", ent_coef=0.01)
        s3 = CurriculumStage(name="S3")
        assert _stage_ent_coef(s1, hp) == 0.01
        assert _stage_ent_coef(s3, hp) == 0.00184
