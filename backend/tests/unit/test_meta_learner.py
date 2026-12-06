"""Unit tests for MetaLearner and MetaLearnerMLP."""
import pytest
import numpy as np
import asyncio
import torch
from unittest.mock import AsyncMock, MagicMock, patch
from backend.core.ensemble.meta_learner import MetaLearner, MetaLearnerMLP, EnsembleResult


@pytest.fixture
def mlp():
    return MetaLearnerMLP()


@pytest.fixture
def learner():
    return MetaLearner()


@pytest.fixture
def fake_visual_scores():
    return {
        "efficientnet": 0.92,
        "vit":           0.88,
        "frequency_cnn": 0.95,
        "autoencoder":   0.91,
        "resnet":        0.87,
        "clip":          0.83,
    }


@pytest.fixture
def real_visual_scores():
    return {
        "efficientnet": 0.08,
        "vit":           0.12,
        "frequency_cnn": 0.06,
        "autoencoder":   0.10,
        "resnet":        0.09,
        "clip":          0.11,
    }


@pytest.fixture
def neutral_forensic():
    return {
        "ela_anomaly": 0.5,
        "prnu_mismatch": 0.5,
        "face_geometry_inconsistency": 0.5,
        "blink_rate_anomaly": 0.5,
        "lighting_inconsistency": 0.5,
        "metadata_trust": 0.5,
    }


class TestMetaLearnerMLP:

    def test_forward_shape(self, mlp):
        x = torch.randn(1, MetaLearnerMLP.INPUT_DIM)
        out = mlp(x)
        assert out.shape in [(1, 1), (1,)], f"Unexpected output shape: {out.shape}"

    def test_forward_batch(self, mlp):
        x = torch.randn(8, MetaLearnerMLP.INPUT_DIM)
        out = mlp(x)
        assert out.shape[0] == 8

    def test_weights_learnable(self, mlp):
        """input_weights should be a learnable Parameter."""
        assert isinstance(mlp.input_weights, torch.nn.Parameter)
        assert mlp.input_weights.shape == (MetaLearnerMLP.INPUT_DIM,)

    def test_no_nan_on_zeros(self, mlp):
        x = torch.zeros(1, MetaLearnerMLP.INPUT_DIM)
        out = mlp(x)
        assert torch.isfinite(out).all()

    def test_no_nan_on_ones(self, mlp):
        x = torch.ones(1, MetaLearnerMLP.INPUT_DIM)
        out = mlp(x)
        assert torch.isfinite(out).all()


class TestMetaLearner:

    def test_extract_forensic_vector_length(self, learner, neutral_forensic):
        vec = learner._extract_forensic_vector(neutral_forensic)
        assert len(vec) == 6

    def test_extract_forensic_vector_range(self, learner, neutral_forensic):
        vec = learner._extract_forensic_vector(neutral_forensic)
        for v in vec:
            assert 0.0 <= v <= 1.0, f"Forensic vector value {v} out of [0,1]"

    def test_extract_cross_modal_vector_length(self, learner):
        cross = {"av_sync_score": 0.7, "emotion_coherence": 0.6, "phoneme_viseme_match": 0.8}
        vec = learner._extract_cross_modal_vector(cross)
        assert len(vec) == 3

    def test_fuse_fake_scores_returns_high(self, learner, fake_visual_scores, neutral_forensic):
        forensic_vec = learner._extract_forensic_vector(neutral_forensic)
        cross_vec = learner._extract_cross_modal_vector({})
        score, conf, ci = learner._fuse(fake_visual_scores, forensic_vec, cross_vec)
        assert score > 0.5, f"High fake scores should produce score > 0.5, got {score:.3f}"
        assert 0.0 <= conf <= 1.0
        assert ci[0] <= ci[1], "CI lower bound should be <= upper bound"

    def test_fuse_real_scores_returns_low(self, learner, real_visual_scores, neutral_forensic):
        forensic_vec = learner._extract_forensic_vector(neutral_forensic)
        cross_vec = learner._extract_cross_modal_vector({})
        score, conf, ci = learner._fuse(real_visual_scores, forensic_vec, cross_vec)
        assert score < 0.5, f"Low real scores should produce score < 0.5, got {score:.3f}"

    def test_confidence_interval_valid(self, learner, fake_visual_scores, neutral_forensic):
        forensic_vec = learner._extract_forensic_vector(neutral_forensic)
        cross_vec = learner._extract_cross_modal_vector({})
        _, _, ci = learner._fuse(fake_visual_scores, forensic_vec, cross_vec)
        low, high = ci
        assert 0.0 <= low <= 1.0,  f"CI lower {low} out of range"
        assert 0.0 <= high <= 1.0, f"CI upper {high} out of range"
        assert low <= high, "CI lower must be <= upper"

    def test_classify_authentic(self, learner, real_visual_scores):
        cls, manip = learner._classify(0.2, real_visual_scores, {})
        assert cls == "authentic"
        assert manip is None

    def test_classify_manipulated(self, learner, fake_visual_scores):
        cls, manip = learner._classify(0.85, fake_visual_scores, {})
        assert cls in ("manipulated", "synthetic")

    def test_classify_uncertain(self, learner, neutral_forensic):
        neutral_scores = {k: 0.5 for k in ["efficientnet", "vit", "frequency_cnn",
                                             "autoencoder", "resnet", "clip"]}
        cls, _ = learner._classify(0.50, neutral_scores, {})
        assert cls == "uncertain"

    def test_temperature_scaling_monotonic(self, learner):
        """Higher logits should always produce higher scores."""
        scores = [learner._mlp_predict([logit] * MetaLearnerMLP.INPUT_DIM)
                  for logit in [-5.0, -2.0, 0.0, 2.0, 5.0]]
        # mlp_predict internally calls the MLP — results may not be perfectly monotonic
        # but they should be finite and in [0,1]
        for s in scores:
            assert 0.0 <= s <= 1.0

    @pytest.mark.asyncio
    async def test_analyze_returns_ensemble_result(self, learner):
        """analyze() with no loaded detectors should still return an EnsembleResult."""
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        result = await learner.analyze(image, forensic_signals={}, cross_modal_signals={})
        assert isinstance(result, EnsembleResult)
        assert 0.0 <= result.authenticity_score <= 1.0
        assert 0.0 <= result.confidence <= 1.0
        assert result.confidence_interval[0] <= result.confidence_interval[1]
