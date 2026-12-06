"""Unit tests for ForensicHeatmapEngine and GradCAMPlusPlus."""
import numpy as np
import pytest
import cv2
import torch
import torch.nn as nn
from backend.core.xai.gradcam_engine import ForensicHeatmapEngine, SuspiciousRegion


@pytest.fixture
def engine():
    return ForensicHeatmapEngine()


@pytest.fixture
def random_image():
    rng = np.random.default_rng(42)
    return (rng.random((224, 224, 3)) * 255).astype(np.uint8)


@pytest.fixture
def small_image():
    return (np.random.rand(64, 64, 3) * 255).astype(np.uint8)


@pytest.fixture
def uniform_heatmap():
    """Uniform heatmap — no suspicious regions expected."""
    return np.full((224, 224), 0.3, dtype=np.float32)


@pytest.fixture
def high_activation_heatmap():
    """Heatmap with a large high-activation blob — should detect a region."""
    h = np.full((224, 224), 0.1, dtype=np.float32)
    h[80:160, 80:160] = 0.9   # 80×80 high activation blob
    return h


class TestForensicHeatmapEngine:

    def test_generate_overlay_shape(self, engine, random_image, high_activation_heatmap):
        overlay = engine.generate_overlay(random_image, high_activation_heatmap)
        assert overlay.shape == random_image.shape

    def test_generate_overlay_dtype(self, engine, random_image, high_activation_heatmap):
        overlay = engine.generate_overlay(random_image, high_activation_heatmap)
        assert overlay.dtype == np.uint8

    def test_overlay_alpha_zero_equals_original(self, engine, random_image, high_activation_heatmap):
        overlay = engine.generate_overlay(random_image, high_activation_heatmap, alpha=0.0)
        assert np.allclose(overlay, random_image, atol=2), (
            "alpha=0 overlay should equal original image (within rounding)"
        )

    def test_no_regions_on_low_heatmap(self, engine, uniform_heatmap, random_image):
        regions = engine.detect_suspicious_regions(
            uniform_heatmap, random_image.shape, threshold=0.65
        )
        assert len(regions) == 0, f"Expected 0 regions on low heatmap, got {len(regions)}"

    def test_detects_region_on_high_heatmap(self, engine, high_activation_heatmap, random_image):
        regions = engine.detect_suspicious_regions(
            high_activation_heatmap, random_image.shape, threshold=0.65
        )
        assert len(regions) >= 1, "Expected at least 1 suspicious region on high-activation heatmap"

    def test_region_bbox_normalised(self, engine, high_activation_heatmap, random_image):
        regions = engine.detect_suspicious_regions(
            high_activation_heatmap, random_image.shape, threshold=0.65
        )
        for r in regions:
            x, y, w, h = r.bbox
            assert 0.0 <= x <= 1.0, f"bbox x={x} out of range"
            assert 0.0 <= y <= 1.0, f"bbox y={y} out of range"
            assert 0.0 < w <= 1.0,  f"bbox w={w} out of range"
            assert 0.0 < h <= 1.0,  f"bbox h={h} out of range"

    def test_region_confidence_in_range(self, engine, high_activation_heatmap, random_image):
        regions = engine.detect_suspicious_regions(
            high_activation_heatmap, random_image.shape, threshold=0.65
        )
        for r in regions:
            assert 0.0 <= r.confidence <= 1.0, f"Region confidence {r.confidence} out of [0,1]"

    def test_max_regions_respected(self, engine, random_image):
        """Should never return more regions than max_regions."""
        noisy = np.random.rand(224, 224).astype(np.float32)
        regions = engine.detect_suspicious_regions(noisy, random_image.shape, threshold=0.1, max_regions=3)
        assert len(regions) <= 3

    def test_annotate_image_same_shape(self, engine, random_image, high_activation_heatmap):
        regions = engine.detect_suspicious_regions(high_activation_heatmap, random_image.shape)
        annotated = engine.annotate_image(random_image, regions)
        assert annotated.shape == random_image.shape

    def test_annotate_does_not_mutate_original(self, engine, random_image):
        original_copy = random_image.copy()
        regions = [SuspiciousRegion(1, (0.1, 0.1, 0.3, 0.3), "texture_anomaly", 0.8, "test")]
        engine.annotate_image(random_image, regions)
        assert np.array_equal(random_image, original_copy), (
            "annotate_image should not mutate the original image"
        )

    def test_region_has_anomaly_type(self, engine, high_activation_heatmap, random_image):
        regions = engine.detect_suspicious_regions(high_activation_heatmap, random_image.shape)
        for r in regions:
            assert r.anomaly_type in engine.ANOMALY_TYPES, (
                f"Unknown anomaly_type: {r.anomaly_type}"
            )

    def test_regions_sorted_by_confidence(self, engine, high_activation_heatmap, random_image):
        regions = engine.detect_suspicious_regions(high_activation_heatmap, random_image.shape)
        confs = [r.confidence for r in regions]
        assert confs == sorted(confs, reverse=True), "Regions should be sorted by confidence (desc)"
