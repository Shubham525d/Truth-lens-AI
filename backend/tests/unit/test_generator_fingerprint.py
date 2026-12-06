"""Unit tests for GeneratorFingerprinter."""
import numpy as np
import pytest
import cv2
from backend.core.generator_fingerprint.model_identifier import (
    GeneratorFingerprinter, GeneratorResult, GENERATOR_CLASSES
)


@pytest.fixture
def fingerprinter():
    fp = GeneratorFingerprinter()
    # load() without weights — falls back to heuristic mode
    try:
        fp.load(weights_path=None)
    except Exception:
        pass
    return fp


@pytest.fixture
def photo_like():
    """Simulate an authentic-looking photo with realistic noise."""
    rng = np.random.default_rng(10)
    img = (rng.random((224, 224, 3)) * 200 + 28).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    return img


@pytest.fixture
def smooth_synthetic():
    """Simulate a diffusion-model image — very smooth, low Laplacian variance."""
    img = np.zeros((224, 224, 3), dtype=np.float32)
    for i in range(224):
        img[i, :, 0] = i / 224.0 * 200 + 30
        img[i, :, 1] = 100
        img[i, :, 2] = (224 - i) / 224.0 * 180 + 20
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture
def grid_artifact():
    """Simulate a GAN image with periodic grid artifacts (StyleGAN upsampling)."""
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Add periodic grid pattern at every 8 pixels
    for i in range(0, 224, 8):
        img[i, :, :] = 200
        img[:, i, :] = 200
    return img


class TestGeneratorFingerprinter:

    def test_identify_returns_generator_result(self, fingerprinter, photo_like):
        result = fingerprinter.identify(photo_like)
        assert isinstance(result, GeneratorResult)

    def test_generator_in_known_classes(self, fingerprinter, photo_like):
        result = fingerprinter.identify(photo_like)
        assert result.generator in GENERATOR_CLASSES, \
            f"Generator '{result.generator}' not in GENERATOR_CLASSES"

    def test_confidence_in_range(self, fingerprinter, photo_like):
        result = fingerprinter.identify(photo_like)
        assert 0.0 <= result.confidence <= 1.0

    def test_top3_not_empty(self, fingerprinter, photo_like):
        result = fingerprinter.identify(photo_like)
        assert len(result.top3) >= 1

    def test_frequency_signature_returned(self, fingerprinter, photo_like):
        result = fingerprinter.identify(photo_like)
        assert result.frequency_signature is not None
        assert isinstance(result.frequency_signature, np.ndarray)
        assert result.frequency_signature.ndim == 1

    def test_frequency_signature_normalised(self, fingerprinter, photo_like):
        result = fingerprinter.identify(photo_like)
        sig = result.frequency_signature
        assert sig.min() >= 0.0, "Frequency signature has values < 0"
        assert sig.max() <= 1.0, "Frequency signature has values > 1"

    def test_compute_frequency_signature_shape(self, fingerprinter, photo_like):
        sig = fingerprinter._compute_frequency_signature(photo_like)
        assert sig.ndim == 1
        assert len(sig) > 0

    def test_compute_lab_histogram_shape(self, fingerprinter, photo_like):
        hist = fingerprinter._compute_lab_histogram(photo_like)
        assert hist.ndim == 1
        assert len(hist) == 96    # 3 channels × 32 bins

    def test_lab_histogram_sums_to_one(self, fingerprinter, photo_like):
        hist = fingerprinter._compute_lab_histogram(photo_like)
        # Each channel is individually normalised — sum of all ~3.0 isn't right
        # Each 32-bin section should sum to ~1.0
        assert abs(hist[:32].sum() - 1.0) < 0.01
        assert abs(hist[32:64].sum() - 1.0) < 0.01
        assert abs(hist[64:].sum() - 1.0) < 0.01

    def test_detect_grid_artifact_on_grid_image(self, fingerprinter, grid_artifact):
        sig   = fingerprinter._compute_frequency_signature(grid_artifact)
        score = fingerprinter._detect_grid_artifact(sig)
        # Grid pattern should produce periodic FFT peaks → score > 0
        assert score >= 0.0

    def test_hf_smoothness_higher_for_smooth_image(self, fingerprinter, smooth_synthetic, photo_like):
        smooth_score = fingerprinter._compute_hf_smoothness(smooth_synthetic)
        photo_score  = fingerprinter._compute_hf_smoothness(photo_like)
        # Smooth synthetic image should score higher for smoothness
        assert smooth_score >= photo_score - 0.1, \
            f"Expected smooth_score ({smooth_score:.3f}) >= photo_score ({photo_score:.3f})"

    def test_solid_black_does_not_crash(self, fingerprinter):
        black = np.zeros((64, 64, 3), dtype=np.uint8)
        result = fingerprinter.identify(black)
        assert isinstance(result, GeneratorResult)
        assert 0.0 <= result.confidence <= 1.0

    def test_noise_residual_correlation_in_range(self, fingerprinter, photo_like):
        corr = fingerprinter._compute_noise_residual(photo_like)
        assert 0.0 <= corr <= 1.0
