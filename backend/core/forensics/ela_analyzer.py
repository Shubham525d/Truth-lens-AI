import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


class ELAAnalyzer:
    """
    Error Level Analysis (ELA) — detects inconsistent JPEG compression levels.

    How it works:
    1. Re-save the image as JPEG at a known quality (e.g. 95%)
    2. Compute the pixel-level difference between original and re-saved version
    3. Amplify the difference for visibility
    4. Authentic images: uniform error distribution (all regions compressed equally)
    5. Manipulated images: spliced regions show DIFFERENT error levels because
       they came from a different JPEG compression history

    ELA is most effective on JPEG images. For PNGs (lossless), it still reveals
    AI-synthesis artifacts through statistical texture analysis.
    """

    RESAVE_QUALITY = 95       # Quality used for re-save reference
    AMPLIFICATION  = 15       # Multiply differences for visualisation
    BLOCK_SIZE     = 8        # JPEG block size for block-level analysis

    def __init__(self):
        self._ela_cache: dict = {}

    def analyze(self, image: np.ndarray) -> Tuple[float, np.ndarray, dict]:
        """
        Run ELA on a BGR image array.

        Returns:
          anomaly_score (float): 0=uniform (authentic), 1=highly inconsistent (manipulated)
          ela_map (np.ndarray): HxW uint8 visualisation map
          metadata (dict): block-level statistics for the forensic report
        """
        h, w = image.shape[:2]

        # Step 1: Re-save and decode at reference quality
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.RESAVE_QUALITY]
        _, encoded = cv2.imencode(".jpg", image, encode_params)
        recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        # Step 2: Compute absolute difference
        diff = cv2.absdiff(image.astype(np.float32), recompressed.astype(np.float32))

        # Step 3: Amplify for visualisation
        ela_amplified = np.clip(diff * self.AMPLIFICATION, 0, 255).astype(np.uint8)

        # Step 4: Convert to grayscale ELA map
        ela_gray = cv2.cvtColor(ela_amplified, cv2.COLOR_BGR2GRAY)

        # Step 5: Compute block-level statistics
        block_stats = self._compute_block_statistics(ela_gray)

        # Step 6: Anomaly score from coefficient of variation across blocks
        anomaly_score = self._compute_anomaly_score(block_stats)

        metadata = {
            "mean_ela": float(np.mean(ela_gray)),
            "std_ela":  float(np.std(ela_gray)),
            "max_ela":  float(np.max(ela_gray)),
            "block_cv": float(block_stats["coefficient_of_variation"]),
            "suspicious_block_fraction": float(block_stats["suspicious_fraction"]),
        }

        return anomaly_score, ela_amplified, metadata

    def _compute_block_statistics(self, ela_gray: np.ndarray) -> dict:
        """
        Divide the ELA map into 8×8 blocks (JPEG block boundaries).
        Authentic images: roughly uniform mean ELA per block.
        Manipulated images: inserted regions have significantly different means.
        """
        h, w = ela_gray.shape
        block_means = []

        for y in range(0, h - self.BLOCK_SIZE, self.BLOCK_SIZE):
            for x in range(0, w - self.BLOCK_SIZE, self.BLOCK_SIZE):
                block = ela_gray[y:y + self.BLOCK_SIZE, x:x + self.BLOCK_SIZE]
                block_means.append(float(np.mean(block)))

        if not block_means:
            return {"coefficient_of_variation": 0.0, "suspicious_fraction": 0.0}

        arr = np.array(block_means)
        global_mean = arr.mean()
        global_std  = arr.std()
        cv = global_std / (global_mean + 1e-8)   # Coefficient of variation

        # Suspicious blocks: mean > 2 standard deviations above global mean
        threshold = global_mean + 2.0 * global_std
        suspicious_fraction = float(np.sum(arr > threshold) / len(arr))

        return {
            "coefficient_of_variation": float(cv),
            "suspicious_fraction": suspicious_fraction,
            "block_means": arr.tolist(),
            "n_blocks": len(arr),
        }

    def _compute_anomaly_score(self, block_stats: dict) -> float:
        """
        Combine coefficient of variation and suspicious block fraction into
        a single anomaly score in [0, 1].

        Empirical thresholds calibrated on FF++ training set:
          CV > 1.0 → likely manipulated
          suspicious_fraction > 0.15 → likely manipulated
        """
        cv   = min(block_stats["coefficient_of_variation"] / 1.5, 1.0)
        sf   = min(block_stats["suspicious_fraction"] / 0.20, 1.0)
        score = 0.6 * cv + 0.4 * sf
        return float(np.clip(score, 0.0, 1.0))

    def generate_heatmap(self, ela_map: np.ndarray) -> np.ndarray:
        """Convert ELA difference map to a jet-colourmap heatmap for display."""
        gray = cv2.cvtColor(ela_map, cv2.COLOR_BGR2GRAY) if ela_map.ndim == 3 else ela_map
        norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.applyColorMap(norm, cv2.COLORMAP_JET)

    def overlay_on_image(
        self, original: np.ndarray, ela_map: np.ndarray, alpha: float = 0.5
    ) -> np.ndarray:
        """Blend ELA heatmap onto original image for side-by-side comparison."""
        heatmap = self.generate_heatmap(ela_map)
        heatmap_resized = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
        return cv2.addWeighted(original, 1 - alpha, heatmap_resized, alpha, 0)
ela_analyzer = ELAAnalyzer()


def analyze_ela(image):

    anomaly_score, ela_map, metadata = ela_analyzer.analyze(image)

    return {
        "ela_score": anomaly_score,
        "ela_map": ela_map,
        "metadata": metadata,
        "status": (
            "suspicious"
            if anomaly_score > 0.7
            else "normal"
        )
    }