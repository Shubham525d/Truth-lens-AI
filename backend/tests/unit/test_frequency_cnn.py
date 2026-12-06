"""Unit tests for FrequencyCNN and FrequencyCNNDetector."""
import numpy as np
import pytest
import torch
from unittest.mock import patch, MagicMock
from backend.core.ensemble.frequency_cnn import FrequencyCNN, FrequencyCNNDetector
from backend.core.ensemble.base_detector import DetectorOutput


@pytest.fixture
def model():
    return FrequencyCNN()


@pytest.fixture
def detector():
    det = FrequencyCNNDetector()
    # Inject a fresh model without loading from disk
    det.model = FrequencyCNN()
    det.model.eval()
    return det


@pytest.fixture
def random_image():
    rng = np.random.default_rng(99)
    return (rng.random((224, 224, 3)) * 255).astype(np.uint8)


class TestFrequencyCNN:

    def test_forward_pass_shape(self, model):
        """Model output should be a scalar logit (1,1) or (1,) tensor."""
        x = torch.randn(1, 3, 224, 224)
        out = model(x)
        assert out.shape in [(1, 1), (1,)], f"Unexpected output shape: {out.shape}"

    def test_fft_features_shape(self, model):
        """FFT feature map should have same spatial dims as input."""
        x = torch.randn(1, 3, 224, 224)
        fft_feat = model.extract_fft_features(x)
        assert fft_feat.shape == x.shape, (
            f"FFT features shape {fft_feat.shape} != input shape {x.shape}"
        )

    def test_fft_features_are_real(self, model):
        """Log-magnitude of FFT must be real-valued."""
        x = torch.randn(1, 3, 64, 64)
        fft_feat = model.extract_fft_features(x)
        assert torch.all(torch.isfinite(fft_feat)), "FFT features contain NaN or Inf"

    def test_phase_features_bounded(self, model):
        """Phase of FFT is bounded to [-π, π]."""
        x = torch.randn(2, 3, 64, 64)
        phase = model.extract_phase_features(x)
        assert phase.min().item() >= -np.pi - 1e-5
        assert phase.max().item() <=  np.pi + 1e-5

    def test_batch_independence(self, model):
        """Model output for each sample should not depend on other samples in batch."""
        x1 = torch.randn(1, 3, 224, 224)
        x2 = torch.randn(1, 3, 224, 224)
        x_batch = torch.cat([x1, x2], dim=0)
        with torch.no_grad():
            out_single = model(x1)
            out_batch  = model(x_batch)
        assert abs(out_single.item() - out_batch[0].item()) < 1e-4, (
            "Batch result differs from single-sample result — possible batch norm issue"
        )

    def test_no_nan_on_solid_colour(self, model):
        """Solid colour images (edge case) must not produce NaN."""
        for val in [0.0, 0.5, 1.0]:
            x = torch.full((1, 3, 64, 64), val)
            with torch.no_grad():
                out = model(x)
            assert torch.isfinite(out).all(), f"NaN/Inf for solid colour value={val}"


class TestFrequencyCNNDetector:

    def test_preprocess_output_shape(self, detector, random_image):
        tensor = detector.preprocess(random_image)
        assert tensor.shape == (1, 3, 224, 224)

    def test_preprocess_normalised(self, detector, random_image):
        """After normalisation, pixel values should span a reasonable range (not 0-255)."""
        tensor = detector.preprocess(random_image)
        # ImageNet-normalised images typically fall in roughly [-3, 3]
        assert tensor.min().item() > -5.0
        assert tensor.max().item() <  5.0

    def test_predict_returns_detector_output(self, detector, random_image):
        output = detector.predict(random_image)
        assert isinstance(output, DetectorOutput)

    def test_predict_score_in_range(self, detector, random_image):
        output = detector.predict(random_image)
        assert 0.0 <= output.score <= 1.0, f"Score {output.score} outside [0,1]"

    def test_predict_confidence_in_range(self, detector, random_image):
        output = detector.predict(random_image)
        assert 0.0 <= output.confidence <= 1.0, f"Confidence {output.confidence} outside [0,1]"

    def test_anomaly_map_correct_shape(self, detector, random_image):
        output = detector.predict(random_image)
        assert output.feature_map is not None
        h, w = random_image.shape[:2]
        assert output.feature_map.shape == (h, w), (
            f"Anomaly map shape {output.feature_map.shape} != image shape ({h},{w})"
        )

    def test_anomaly_map_normalised(self, detector, random_image):
        output = detector.predict(random_image)
        assert 0.0 <= output.feature_map.min() <= 1.0
        assert 0.0 <= output.feature_map.max() <= 1.0

    def test_metadata_contains_domain(self, detector, random_image):
        output = detector.predict(random_image)
        assert output.metadata is not None
        assert output.metadata.get("domain") == "frequency"

    def test_temperature_scaling(self, detector):
        """Temperature scaling must map large positive logit to near-1 score."""
        score_high = detector.temperature_scale(10.0)
        score_low  = detector.temperature_scale(-10.0)
        score_zero = detector.temperature_scale(0.0)
        assert score_high > 0.95
        assert score_low  < 0.05
        assert abs(score_zero - 0.5) < 0.01

    def test_load_without_weights_does_not_crash(self):
        """load() should succeed even when model weights file doesn't exist."""
        det = FrequencyCNNDetector()
        with patch("core.ensemble.frequency_cnn.model_registry") as mock_reg:
            entry = MagicMock()
            entry.path.exists.return_value = False
            mock_reg.get.return_value = entry
            det.load()   # Should warn but not raise
        assert det.is_loaded()
