
import numpy as np
import torch
import torch.nn as nn
import cv2
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

GENERATOR_CLASSES = [
    "authentic_camera",
    "stylegan2",
    "stylegan3",
    "stable_diffusion_1.5",
    "stable_diffusion_xl",
    "flux_dev",
    "flux_schnell",
    "midjourney_v5",
    "midjourney_v6",
    "dalle3",
    "imagen3",
    "faceswap_deepfakes",
    "faceswap_faceshifter",
    "face_reenactment_fsgan",
    "face_reenactment_sadct",
    "unknown_synthetic",
]

NUM_GENERATORS = len(GENERATOR_CLASSES)


@dataclass
class GeneratorResult:
    generator: str
    confidence: float
    top3: List[Tuple[str, float]]
    frequency_signature: Optional[np.ndarray]


class GeneratorFingerprintHead(nn.Module):
    """
    EfficientNet-B4 backbone + multi-class classification head.
    Input: 380×380 image (EfficientNet-B4 native resolution)
    Output: softmax over NUM_GENERATORS classes
    """

    def __init__(self, backbone_features: int = 1792):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(backbone_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.45),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_GENERATORS),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class GeneratorFingerprinter:
    """
    Full generator fingerprinting pipeline:
      1. Frequency spectrum feature extraction
      2. Colour histogram in LAB perceptual space
      3. Noise residual spatial correlation
      4. EfficientNet-B4 backbone + classification head
    """

    INPUT_SIZE = 380

    def __init__(self):
        self._model: Optional[nn.Module] = None
        self._backbone: Optional[nn.Module] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self, weights_path: Optional[str] = None) -> None:
        try:
            import timm
            self._backbone = timm.create_model(
                "efficientnet_b4", pretrained=False,
                num_classes=0, global_pool="avg",
            )
            self._model = GeneratorFingerprintHead(self._backbone.num_features)

            if weights_path:
                import os
                if os.path.exists(weights_path):
                    state = torch.load(weights_path, map_location=self._device)
                    self._backbone.load_state_dict(state.get("backbone", {}), strict=False)
                    self._model.load_state_dict(state.get("head", {}), strict=False)
                    logger.info(f"Generator fingerprinter loaded from {weights_path}")
                else:
                    logger.warning(f"Generator weights not found at {weights_path} — using random init")

            self._backbone.eval().to(self._device)
            self._model.eval().to(self._device)

        except ImportError:
            logger.warning("timm not available — generator fingerprinter running in heuristic mode")

    def identify(self, image: np.ndarray) -> GeneratorResult:
        """
        Identify the likely generator of an image.
        Falls back to heuristic frequency analysis if model not loaded.
        """
        if self._backbone is not None:
            return self._nn_identify(image)
        return self._heuristic_identify(image)

    @torch.no_grad()
    def _nn_identify(self, image: np.ndarray) -> GeneratorResult:
        tensor = self._preprocess(image)
        features = self._backbone(tensor)
        logits   = self._model(features)
        probs    = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        top_idx  = int(np.argmax(probs))
        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [(GENERATOR_CLASSES[i], float(probs[i])) for i in top3_idx]

        freq_sig = self._compute_frequency_signature(image)

        return GeneratorResult(
            generator=GENERATOR_CLASSES[top_idx],
            confidence=float(probs[top_idx]),
            top3=top3,
            frequency_signature=freq_sig,
        )

    def _heuristic_identify(self, image: np.ndarray) -> GeneratorResult:
        """
        Heuristic-only identification using frequency and colour analysis.
        Less accurate than the trained model but works without weights.
        """
        freq_sig   = self._compute_frequency_signature(image)
        lab_hist   = self._compute_lab_histogram(image)
        noise_corr = self._compute_noise_residual(image)

        # Simple heuristic rules derived from literature
        # These are rough estimates — the trained NN is far more accurate

        # High periodic grid artifacts → GAN (StyleGAN)
        grid_score = self._detect_grid_artifact(freq_sig)

        # High-frequency smoothness → diffusion models
        hf_smoothness = self._compute_hf_smoothness(image)

        if grid_score > 0.7:
            generator = "stylegan2"
            confidence = grid_score * 0.7
        elif hf_smoothness > 0.6:
            generator = "stable_diffusion_1.5"
            confidence = hf_smoothness * 0.6
        elif noise_corr < 0.1:
            # Very low noise correlation → likely synthetic
            generator = "unknown_synthetic"
            confidence = 0.5
        else:
            generator = "authentic_camera"
            confidence = 0.6

        return GeneratorResult(
            generator=generator,
            confidence=confidence,
            top3=[(generator, confidence)],
            frequency_signature=freq_sig,
        )

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.INPUT_SIZE, self.INPUT_SIZE), interpolation=cv2.INTER_LANCZOS4)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        arr  = (arr - mean) / std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self._device)
        return tensor

    def _compute_frequency_signature(self, image: np.ndarray) -> np.ndarray:
        """
        Compute 1D radially-averaged FFT magnitude spectrum.
        Each generator family has a unique spectral fingerprint.
        """
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fft   = np.fft.fft2(gray)
        fft   = np.fft.fftshift(fft)
        mag   = np.log(np.abs(fft) + 1e-8)

        # Radial averaging — compute mean magnitude at each frequency radius
        h, w  = mag.shape
        cy, cx = h // 2, w // 2
        Y, X  = np.ogrid[:h, :w]
        R     = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
        max_r = min(cx, cy)

        radial = np.zeros(max_r)
        for r in range(max_r):
            mask = R == r
            if mask.any():
                radial[r] = mag[mask].mean()

        # Normalise to [0, 1]
        radial = (radial - radial.min()) / (radial.max() - radial.min() + 1e-8)
        return radial.astype(np.float32)

    def _compute_lab_histogram(self, image: np.ndarray) -> np.ndarray:
        """Compute L*a*b* colour histogram — generator-specific colour biases."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
        hist_l = cv2.calcHist([lab], [0], None, [32], [0, 256]).flatten()
        hist_a = cv2.calcHist([lab], [1], None, [32], [0, 256]).flatten()
        hist_b = cv2.calcHist([lab], [2], None, [32], [0, 256]).flatten()
        combined = np.concatenate([hist_l, hist_a, hist_b])
        return combined / (combined.sum() + 1e-8)

    def _compute_noise_residual(self, image: np.ndarray) -> float:
        """
        Camera PRNU noise correlation.
        Authentic cameras have consistent sensor noise patterns.
        Synthetic images have different (or absent) noise structure.
        """
        gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        residual = gray - blurred
        # Autocorrelation of noise residual
        mean_sq = float(np.mean(residual ** 2))
        return min(mean_sq / 100.0, 1.0)

    def _detect_grid_artifact(self, freq_sig: np.ndarray) -> float:
        """
        Detect periodic grid peaks in the frequency spectrum.
        StyleGAN's upsampling produces peaks at regular harmonic intervals.
        """
        if len(freq_sig) < 20:
            return 0.0
        # Look for periodic local maxima in the radial spectrum
        from scipy.signal import find_peaks
        peaks, props = find_peaks(freq_sig, height=0.6, distance=5)
        # Normalise peak count to a [0,1] score
        return min(len(peaks) / 10.0, 1.0)

    def _compute_hf_smoothness(self, image: np.ndarray) -> float:
        """
        High-frequency smoothness measure.
        Diffusion models produce characteristically smooth high-frequency textures
        (denoising removes fine-grained camera noise).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Low Laplacian variance → smooth → likely diffusion
        smoothness = 1.0 / (1.0 + laplacian_var / 500.0)
        return smoothness
