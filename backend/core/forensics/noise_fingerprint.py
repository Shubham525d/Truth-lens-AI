
import numpy as np
import cv2
from typing import Optional, Tuple
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


class PRNUAnalyzer:
    """
    PRNU-based camera fingerprint analysis.

    In forensic investigations, PRNU is used to:
    1. Link images to a specific camera (device attribution)
    2. Detect splicing (PRNU mismatch between regions)
    3. Identify AI-generated images (absence of PRNU)

    This implementation uses the Mihcak noise extraction filter
    (Mihcak et al., 1999) which is standard in forensic literature.
    """

    FILTER_SIGMA = 3.0     # Gaussian sigma for Mihcak denoising filter

    def extract_noise_residual(self, image: np.ndarray) -> np.ndarray:
        """
        Extract camera noise residual (PRNU estimate) from an image.
        The residual = original - denoised version.

        Returns: HxW float32 noise map
        """
        # Work in float32 for precision
        img_f = image.astype(np.float32) / 255.0

        # Process each channel separately
        noise_channels = []
        for c in range(img_f.shape[2] if img_f.ndim == 3 else 1):
            channel = img_f[:, :, c] if img_f.ndim == 3 else img_f
            # Mihcak-style wavelet denoising approximated via Gaussian
            denoised = cv2.GaussianBlur(channel, (0, 0), self.FILTER_SIGMA)
            noise_channels.append(channel - denoised)

        if len(noise_channels) == 1:
            return noise_channels[0]
        # Combine channels — luminance-weighted
        return (0.299 * noise_channels[0] +
                0.587 * noise_channels[1] +
                0.114 * noise_channels[2])

    def compute_prnu_correlation(
        self,
        noise_residual: np.ndarray,
        reference_prnu: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute Pearson correlation between image noise residual and
        a reference PRNU fingerprint.

        If no reference is provided, computes internal noise consistency
        (block-level self-consistency score).

        Returns: correlation score in [-1, 1]
          High positive → consistent PRNU (authentic)
          Near zero / negative → inconsistent (manipulated or synthetic)
        """
        if reference_prnu is not None:
            # Align dimensions
            min_h = min(noise_residual.shape[0], reference_prnu.shape[0])
            min_w = min(noise_residual.shape[1], reference_prnu.shape[1])
            n = noise_residual[:min_h, :min_w].flatten()
            r = reference_prnu[:min_h, :min_w].flatten()
            corr = float(np.corrcoef(n, r)[0, 1])
            return corr if np.isfinite(corr) else 0.0

        return self._internal_consistency(noise_residual)

    def _internal_consistency(self, noise: np.ndarray) -> float:
        """
        Block-level self-consistency of noise pattern.
        Authentic images: noise is spatially consistent across blocks.
        Spliced images: noise changes abruptly at splice boundaries.
        AI-generated: noise is either absent or periodically structured.
        """
        h, w = noise.shape
        block_size = 64
        block_means = []

        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = noise[y:y + block_size, x:x + block_size]
                block_means.append(float(np.mean(np.abs(block))))

        if len(block_means) < 4:
            return 0.5

        arr = np.array(block_means)
        cv  = arr.std() / (arr.mean() + 1e-8)   # Coefficient of variation
        # Low CV → consistent noise → authentic
        # High CV → inconsistent noise → manipulated
        consistency = 1.0 / (1.0 + cv * 5.0)
        return float(np.clip(consistency, 0.0, 1.0))

    def compute_mismatch_score(self, image: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Compute a PRNU mismatch score and a spatial mismatch map.

        Returns:
          mismatch_score: 0 (consistent = authentic) → 1 (inconsistent = manipulated)
          mismatch_map: HxW float32 showing where noise is inconsistent
        """
        noise = self.extract_noise_residual(image)
        consistency = self._internal_consistency(noise)
        mismatch_score = float(1.0 - consistency)

        # Spatial mismatch map: local variance of noise vs global variance
        h, w = noise.shape
        global_var = float(np.var(noise)) + 1e-8
        mismatch_map = np.zeros((h, w), dtype=np.float32)
        block_size = 32

        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = noise[y:y + block_size, x:x + block_size]
                local_var = float(np.var(block))
                # High local/global variance ratio → anomalous block
                ratio = local_var / global_var
                mismatch_map[y:y + block_size, x:x + block_size] = min(ratio, 2.0) / 2.0

        return mismatch_score, mismatch_map
    def generate_heatmap(self, mismatch_map):

        normalized = cv2.normalize(
            mismatch_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        return cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

    def detect_synthetic(self, image: np.ndarray) -> float:
        """
        Heuristic: AI-generated images typically have very low PRNU energy
        because they are computed mathematically, not optically captured.

        Returns: probability of being synthetic (0=authentic, 1=synthetic)
        """
        noise = self.extract_noise_residual(image)
        noise_energy = float(np.mean(noise ** 2))
        # Authentic camera images: energy typically > 1e-5
        # Synthetic images: energy typically < 1e-6
        synthetic_score = 1.0 / (1.0 + noise_energy / 1e-5)
        return float(np.clip(synthetic_score, 0.0, 1.0))
prnu_analyzer = PRNUAnalyzer()


def analyze_noise(image):

    mismatch_score, mismatch_map = (
        prnu_analyzer.compute_mismatch_score(image)
    )

    synthetic_score = (
        prnu_analyzer.detect_synthetic(image)
    )

    return {
        "mismatch_score": mismatch_score,
        "synthetic_score": synthetic_score,
        "mismatch_map": mismatch_map,
        "status": (
            "suspicious"
            if mismatch_score > 0.6
            else "normal"
        )
    }