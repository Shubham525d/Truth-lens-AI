from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any
import torch
import numpy as np
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DetectorOutput:
    """Standardised output from every detector in the ensemble."""
    score: float                    # 0.0 = authentic, 1.0 = manipulated/synthetic
    confidence: float               # Model's internal confidence in its score
    feature_map: Optional[np.ndarray] = None  # For Grad-CAM extraction
    metadata: Optional[Dict[str, Any]] = None  # Model-specific extras


class BaseDetector(ABC):
    """
    Abstract base class for all TruthLens ensemble detectors.

    Every detector:
      - Loads its model weights once at startup
      - Preprocesses input to its expected format
      - Returns a calibrated DetectorOutput (scores MUST be temperature-scaled)
      - Runs on GPU if available, falls back to CPU gracefully
    """

    def __init__(self, model_key: str):
        self.model_key = model_key
        self.device = self._select_device()
        self.model: Optional[torch.nn.Module] = None
        self._temperature: float = 1.0   # Set after calibration
        logger.info(f"{self.__class__.__name__} initialised on {self.device}")

    def _select_device(self) -> torch.device:
        from backend.config.settings import settings
        if settings.enable_gpu and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory. Called once at application startup."""
        ...

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Convert a numpy HWC BGR image (from OpenCV) to a model-ready tensor.
        Must handle: resize, normalise, add batch dimension.
        """
        ...

    @abstractmethod
    def predict(self, image: np.ndarray) -> DetectorOutput:
        """
        Run inference and return a DetectorOutput with a calibrated score.
        Must NEVER return raw logits — always apply temperature scaling.
        """
        ...

    def temperature_scale(self, logit: float) -> float:
        """
        Apply temperature scaling for calibrated probability output.
        temperature > 1 → softer (more uncertain), < 1 → sharper.
        Calibrated on a held-out validation set after training.
        """
        import math
        scaled = logit / self._temperature
        return 1.0 / (1.0 + math.exp(-scaled))

    def set_temperature(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError(f"Temperature must be > 0, got {temperature}")
        self._temperature = temperature
        logger.info(f"{self.__class__.__name__} temperature set to {temperature:.3f}")

    def is_loaded(self) -> bool:
        return self.model is not None

    def to_eval(self) -> None:
        if self.model:
            self.model.eval()
            self.model.to(self.device)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"key={self.model_key}, "
            f"device={self.device}, "
            f"loaded={self.is_loaded()}, "
            f"T={self._temperature:.3f})"
        )
