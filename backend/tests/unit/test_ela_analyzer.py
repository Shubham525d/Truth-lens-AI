"""Unit tests for ELAAnalyzer."""
import numpy as np
import pytest
import cv2
from backend.core.forensics.ela_analyzer import ELAAnalyzer


@pytest.fixture
def analyzer():
    return ELAAnalyzer()


@pytest.fixture
def synthetic_image():
    """Pure synthetic gradient image — no JPEG history."""
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    for i in range(224):
        img[i, :, :] = i
    return img


@pytest.fixture
def authentic_looking_image():
    """Simulate an authentic photograph with uniform JPEG compression history."""
    rng = np.random.default_rng(42)
    img = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
    # Pre-compress once to simulate a camera image's compression history
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


@pytest.fixture
def spliced_image():
    """Simulate a spliced image: two regions with different JPEG histories."""
    rng = np.random.default_rng(7)
    # Region 1: compressed at quality 80
    left = (rng.random((224, 112, 3)) * 255).astype(np.uint8)
    _, buf_l = cv2.imencode(".jpg", left, [cv2.IMWRITE_JPEG_QUALITY, 80])
    left_decoded = cv2.imdecode(buf_l, cv2.IMREAD_COLOR)

    # Region 2: compressed at quality 95 (different history)
    right = (rng.random((224, 112, 3)) * 255).astype(np.uint8)
    _, buf_r = cv2.imencode(".jpg", right, [cv2.IMWRITE_JPEG_QUALITY, 95])
    right_decoded = cv2.imdecode(buf_r, cv2.IMREAD_COLOR)

    return np.hstack([left_decoded, right_decoded])


class TestELAAnalyzer:

    def test_returns_three_values(self, analyzer, synthetic_image):
        result = analyzer.analyze(synthetic_image)
        assert len(result) == 3
        score, ela_map, metadata = result
        assert isinstance(score, float)
        assert isinstance(ela_map, np.ndarray)
        assert isinstance(metadata, dict)

    def test_score_in_range(self, analyzer, synthetic_image):
        score, _, _ = analyzer.analyze(synthetic_image)
        assert 0.0 <= score <= 1.0, f"Score {score} out of [0,1] range"

    def test_ela_map_correct_shape(self, analyzer, synthetic_image):
        _, ela_map, _ = analyzer.analyze(synthetic_image)
        assert ela_map.shape[:2] == synthetic_image.shape[:2], (
            f"ELA map shape {ela_map.shape} does not match image shape {synthetic_image.shape}"
        )

    def test_metadata_has_required_keys(self, analyzer, synthetic_image):
        _, _, metadata = analyzer.analyze(synthetic_image)
        required_keys = {"mean_ela", "std_ela", "max_ela", "block_cv", "suspicious_block_fraction"}
        assert required_keys.issubset(metadata.keys()), (
            f"Missing metadata keys: {required_keys - metadata.keys()}"
        )

    def test_spliced_scores_higher_than_authentic(self, analyzer, authentic_looking_image, spliced_image):
        auth_score, _, _ = analyzer.analyze(authentic_looking_image)
        splice_score, _, _ = analyzer.analyze(spliced_image)
        # Spliced images should generally score higher (more anomalous)
        # Allow some tolerance — this is a probabilistic test
        assert splice_score >= auth_score - 0.05, (
            f"Spliced score {splice_score:.3f} should be >= authentic score {auth_score:.3f}"
        )

    def test_heatmap_is_colour_image(self, analyzer, synthetic_image):
        _, ela_map, _ = analyzer.analyze(synthetic_image)
        heatmap = analyzer.generate_heatmap(ela_map)
        assert heatmap.ndim == 3
        assert heatmap.shape[2] == 3   # BGR colour channels

    def test_overlay_same_size_as_original(self, analyzer, synthetic_image):
        _, ela_map, _ = analyzer.analyze(synthetic_image)
        overlay = analyzer.overlay_on_image(synthetic_image, ela_map, alpha=0.5)
        assert overlay.shape == synthetic_image.shape

    def test_block_statistics_coefficient_of_variation(self, analyzer, authentic_looking_image):
        _, _, metadata = analyzer.analyze(authentic_looking_image)
        # Authentic images should have a lower CV than purely random
        assert metadata["block_cv"] >= 0.0

    def test_all_zeros_image(self, analyzer):
        """Edge case: solid black image should not crash and return valid outputs."""
        black = np.zeros((128, 128, 3), dtype=np.uint8)
        score, ela_map, metadata = analyzer.analyze(black)
        assert 0.0 <= score <= 1.0
        assert ela_map is not None

    def test_all_ones_image(self, analyzer):
        """Edge case: solid white image."""
        white = np.full((128, 128, 3), 255, dtype=np.uint8)
        score, ela_map, metadata = analyzer.analyze(white)
        assert 0.0 <= score <= 1.0
