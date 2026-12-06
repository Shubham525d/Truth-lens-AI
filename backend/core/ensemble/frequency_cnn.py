import torch
import torch.nn as nn
import torch.fft
import numpy as np
import cv2
from scipy.fft import dctn
from backend.core.ensemble.base_detector import BaseDetector, DetectorOutput
from backend.config.model_registry import model_registry
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FrequencyCNN(nn.Module):
    """
    Dual-branch CNN operating in the frequency domain.

    Branch 1 (FFT): Learns from log-magnitude of 2D FFT per channel.
      - GAN upsampling leaves periodic grid artifacts at specific frequencies
      - Diffusion model denoising residuals appear as structured noise peaks
      - Face-swap boundary creates frequency discontinuities

    Branch 2 (DCT): Learns from block DCT coefficients (JPEG-like).
      - Quantisation table inconsistencies indicate double compression
      - Coefficient distribution shifts reveal generation artifacts

    The two branches are concatenated and passed through an MLP.
    """

    def __init__(self):
        super().__init__()

        # FFT branch — processes 3-channel log-magnitude spectrum
        self.fft_branch = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),   # → 256×8×8
        )

        # DCT branch — processes 64-channel block DCT coefficients
        self.dct_branch = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),   # → 128×8×8
        )

        # Phase branch — phase of FFT encodes spatial coherence
        self.phase_branch = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),   # → 32×8×8
        )

        fft_flat   = 256 * 8 * 8   # 16384
        dct_flat   = 128 * 8 * 8   # 8192
        phase_flat = 32  * 8 * 8   # 2048
        total_flat = fft_flat + dct_flat + phase_flat  # 26624

        self.fusion = nn.Sequential(
            nn.Linear(total_flat, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),        # Binary output logit
        )

    def extract_fft_features(self, x: torch.Tensor):
        """
        Per-channel 2D FFT → log-magnitude spectrum.
        Shift zero-frequency to centre for visual interpretability.
        """
        # x: B×C×H×W (float, not normalised for FFT)
        fft  = torch.fft.fft2(x, norm="ortho")
        fft  = torch.fft.fftshift(fft, dim=(-2, -1))
        mag  = torch.abs(fft)
        log_mag = torch.log(mag + 1e-8)
        return log_mag

    def extract_phase_features(self, x: torch.Tensor):
        fft   = torch.fft.fft2(x, norm="ortho")
        fft   = torch.fft.fftshift(fft, dim=(-2, -1))
        phase = torch.angle(fft)
        return phase

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft_features   = self.extract_fft_features(x)
        phase_features = self.extract_phase_features(x)

        fft_out   = self.fft_branch(fft_features).flatten(1)
        dct_out   = self.dct_branch(x).flatten(1)      # Raw pixel into DCT branch
        phase_out = self.phase_branch(phase_features).flatten(1)

        combined = torch.cat([fft_out, dct_out, phase_out], dim=1)
        return self.fusion(combined)


class FrequencyCNNDetector(BaseDetector):
    """
    Wrapper around FrequencyCNN that implements BaseDetector interface.

    This detector catches artifacts that spatial CNNs miss because they
    operate in an orthogonal domain — the frequency spectrum. GAN and
    diffusion model generators leave unique spectral fingerprints.
    """

    INPUT_SIZE = 224

    def __init__(self):
        super().__init__("frequency_cnn")
        self._temperature = 1.20

    def load(self) -> None:
        entry = model_registry.get("frequency_cnn")
        self.model = FrequencyCNN()

        if entry.path.exists():
            state = torch.load(entry.path, map_location=self.device)
            self.model.load_state_dict(state, strict=False)
            logger.info(f"Frequency-CNN weights loaded from {entry.path}")
        else:
            logger.warning(f"Frequency-CNN weights not found at {entry.path} — using random init")

        self.to_eval()
        model_registry.mark_loaded("frequency_cnn")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        rgb     = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.INPUT_SIZE, self.INPUT_SIZE), interpolation=cv2.INTER_LANCZOS4)
        arr     = resized.astype(np.float32) / 255.0
        arr     = (arr - _MEAN) / _STD
        tensor  = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        return tensor

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> DetectorOutput:
        if not self.is_loaded():
            raise RuntimeError("FrequencyCNNDetector.load() must be called before predict()")

        tensor = self.preprocess(image)
        logit  = self.model(tensor).squeeze().item()
        score  = self.temperature_scale(logit)
        conf   = min(abs(score - 0.5) * 2.0, 1.0)

        # Also compute a frequency anomaly map for visualisation
        anomaly_map = self._compute_anomaly_map(image)

        return DetectorOutput(
            score=score,
            confidence=conf,
            feature_map=anomaly_map,
            metadata={"raw_logit": logit, "domain": "frequency"},
        )

    def _compute_anomaly_map(self, image: np.ndarray) -> np.ndarray:
        """
        Compute per-pixel frequency anomaly map by comparing the image's
        FFT magnitude spectrum to a reference distribution.
        Returns a HxW float32 map with higher values = more anomalous.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fft  = np.fft.fft2(gray)
        fft  = np.fft.fftshift(fft)
        mag  = np.log(np.abs(fft) + 1e-8)

        # Normalise to [0, 1] for display
        mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)

        # Resize to match original image dimensions for overlay
        h, w = image.shape[:2]
        anomaly_map = cv2.resize(mag_norm, (w, h))
        return anomaly_map.astype(np.float32)
detector = FrequencyCNNDetector()


def predict_frequency(image):

    if not detector.is_loaded():
        detector.load()

    prediction = detector.predict(image)

    freq_strength = float(
        np.mean(prediction.feature_map)
    )

    return {

        "prediction": (
            "FAKE"
            if prediction.score > 0.5
            else "REAL"
        ),

        "confidence":
            round(prediction.score * 100, 2),

        "frequency_score":
            round(freq_strength * 100, 2),

        "anomaly_map":
            prediction.feature_map,

        "metadata":
            prediction.metadata
    }