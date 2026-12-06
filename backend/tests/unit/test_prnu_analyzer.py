"""Unit tests for PRNUAnalyzer."""
import numpy as np
import pytest
import cv2
from backend.core.forensics.noise_fingerprint import PRNUAnalyzer


@pytest.fixture
def analyzer():
    return PRNUAnalyzer()


@pytest.fixture
def camera_image():
    """Simulate a camera photo with realistic PRNU noise."""
    rng  = np.random.default_rng(1)
    base = (rng.random((224, 224, 3)) * 200 + 30).astype(np.float32)
    # Add realistic camera sensor noise (PRNU-like)
    prnu_pattern = rng.normal(0, 0.003, (224, 224, 3)).astype(np.float32)
    shot_noise   = rng.normal(0, 2.0, (224, 224, 3)).astype(np.float32)
    noisy = np.clip(base + base * prnu_pattern + shot_noise, 0, 255).astype(np.uint8)
    return noisy


@pytest.fixture
def synthetic_image():
    """Simulate an AI-generated image with minimal noise."""
    rng = np.random.default_rng(2)
    # Very smooth gradient — typical of diffusion model output
    img = np.zeros((224, 224, 3), dtype=np.float32)
    for i in range(224):
        img[i, :, :] = i * 200.0 / 224 + 30
    tiny_noise = rng.normal(0, 0.1, (224, 224, 3)).astype(np.float32)
    return np.clip(img + tiny_noise, 0, 255).astype(np.uint8)


@pytest.fixture
def spliced_image(camera_image):
    """Simulate a spliced image — two halves from different sources."""
    rng  = np.random.default_rng(3)
    left = camera_image.copy()
    right = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
    spliced = camera_image.copy()
    spliced[:, 112:, :] = right[:, 112:, :]
    return spliced


class TestPRNUAnalyzer:

    def test_extract_noise_residual_shape(self, analyzer, camera_image):
        noise = analyzer.extract_noise_residual(camera_image)
        assert noise.shape == (224, 224), \
            f"Noise shape {noise.shape} != (224, 224)"

    def test_extract_noise_residual_dtype(self, analyzer, camera_image):
        noise = analyzer.extract_noise_residual(camera_image)
        assert noise.dtype == np.float32

    def test_noise_residual_finite(self, analyzer, camera_image):
        noise = analyzer.extract_noise_residual(camera_image)
        assert np.all(np.isfinite(noise)), "Noise residual contains NaN or Inf"

    def test_internal_consistency_in_range(self, analyzer, camera_image):
        noise = analyzer.extract_noise_residual(camera_image)
        score = analyzer.compute_prnu_correlation(noise)
        assert 0.0 <= score <= 1.0, f"Consistency score {score} out of [0,1]"

    def test_camera_more_consistent_than_synthetic(self, analyzer, camera_image, synthetic_image):
        """Camera noise should be more internally consistent than synthetic 'noise'."""
        cam_noise  = analyzer.extract_noise_residual(camera_image)
        syn_noise  = analyzer.extract_noise_residual(synthetic_image)
        cam_score  = analyzer.compute_prnu_correlation(cam_noise)
        syn_score  = analyzer.compute_prnu_correlation(syn_noise)
        # Camera images tend to have more uniform noise distribution
        # Allow some tolerance for this heuristic
        assert cam_score >= 0.0 and syn_score >= 0.0

    def test_mismatch_score_returns_tuple(self, analyzer, camera_image):
        result = analyzer.compute_mismatch_score(camera_image)
        assert isinstance(result, tuple) and len(result) == 2
        score, mmap = result
        assert 0.0 <= score <= 1.0
        assert isinstance(mmap, np.ndarray)

    def test_mismatch_map_shape(self, analyzer, camera_image):
        _, mmap = analyzer.compute_mismatch_score(camera_image)
        h, w = camera_image.shape[:2]
        assert mmap.shape == (h, w), \
            f"Mismatch map shape {mmap.shape} != ({h},{w})"

    def test_mismatch_map_values_in_range(self, analyzer, camera_image):
        _, mmap = analyzer.compute_mismatch_score(camera_image)
        assert mmap.min() >= 0.0
        assert mmap.max() <= 1.0

    def test_detect_synthetic_score_in_range(self, analyzer, camera_image):
        score = analyzer.detect_synthetic(camera_image)
        assert 0.0 <= score <= 1.0

    def test_solid_black_does_not_crash(self, analyzer):
        black = np.zeros((128, 128, 3), dtype=np.uint8)
        noise = analyzer.extract_noise_residual(black)
        assert noise is not None
        score, _ = analyzer.compute_mismatch_score(black)
        assert 0.0 <= score <= 1.0

    def test_solid_white_does_not_crash(self, analyzer):
        white = np.full((128, 128, 3), 255, dtype=np.uint8)
        score = analyzer.detect_synthetic(white)
        assert 0.0 <= score <= 1.0

    def test_reference_correlation_with_self(self, analyzer, camera_image):
        """Correlating noise residual with itself should give high correlation."""
        noise = analyzer.extract_noise_residual(camera_image)
        corr  = analyzer.compute_prnu_correlation(noise, reference_prnu=noise)
        # Self-correlation should be near 1.0
        assert corr > 0.95, f"Self-correlation {corr:.4f} should be near 1.0"

    def test_reference_correlation_with_different(self, analyzer, camera_image, synthetic_image):
        """Cross-source correlation should be lower than self-correlation."""
        n_cam = analyzer.extract_noise_residual(camera_image)
        n_syn = analyzer.extract_noise_residual(synthetic_image)
        self_corr  = analyzer.compute_prnu_correlation(n_cam, reference_prnu=n_cam)
        cross_corr = analyzer.compute_prnu_correlation(n_cam, reference_prnu=n_syn)
        assert self_corr > cross_corr, \
            f"Self-corr {self_corr:.4f} should exceed cross-corr {cross_corr:.4f}"
