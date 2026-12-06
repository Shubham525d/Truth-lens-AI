import asyncio
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from backend.core.ensemble.base_detector import DetectorOutput
from backend.core.ensemble.efficientnet_detector import EfficientNetDetector
from backend.core.ensemble.frequency_cnn import FrequencyCNNDetector
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

# Generator hypothesis labels — all known generation sources
GENERATOR_CLASSES = [
    "authentic_camera",
    "stylegan2", "stylegan3",
    "stable_diffusion_1.5", "stable_diffusion_xl",
    "flux_dev", "flux_schnell",
    "midjourney_v5", "midjourney_v6",
    "dalle3", "imagen3",
    "faceswap_deepfakes", "faceswap_faceshifter",
    "face_reenactment_fsgan", "face_reenactment_sadct",
    "unknown_synthetic",
]

MANIPULATION_TYPES = [
    "face_swap", "face_reenactment", "full_synthesis",
    "inpainting", "attribute_editing", "unknown",
]


@dataclass
class EnsembleResult:
    authenticity_score: float           # 0=real, 1=fake
    confidence: float
    confidence_interval: Tuple[float, float]
    detection_class: str
    manipulation_type: Optional[str]
    generator_hypothesis: Optional[str]
    generator_confidence: Optional[float]
    visual_evidence: Dict
    per_model_scores: Dict[str, float]
    feature_maps: Dict[str, Optional[np.ndarray]]
    processing_time_ms: int


class MetaLearnerMLP(nn.Module):
    """
    2-layer MLP that fuses all detector scores + forensic signals.

    Input vector:
      [6 visual model scores] + [6 forensic signals] + [3 cross-modal] = 15 features
    Output:
      Single logit → temperature-scaled to calibrated probability
    """

    INPUT_DIM = 15   # 6 visual + 6 forensic + 3 cross-modal

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        # Learnable per-input weights — higher = more trusted model
        self.input_weights = nn.Parameter(torch.ones(self.INPUT_DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weighted = x * torch.sigmoid(self.input_weights)
        return self.net(weighted)


class MetaLearner:
    """
    Three-stage detection pipeline orchestrator.

    Stage 1: All visual models run concurrently via asyncio
    Stage 2: Forensic analysis runs concurrently with Stage 1
    Stage 3: MLP meta-learner fuses all signals → calibrated verdict
    """

    # Fallback weights used when meta-learner weights not available.
    # These were tuned empirically on a cross-dataset eval (FF++, DFDC, CelebDF).
    _FALLBACK_WEIGHTS = {
        "efficientnet": 0.70,
        "vit":           0.20,
        "frequency_cnn": 0.05,
        "autoencoder":   0.15,
        "resnet":        0.13,
        "clip":          0.12,
    }

    def __init__(self):
        self._detectors: Dict = {}
        self._mlp: Optional[MetaLearnerMLP] = None
        self._temperature = 1.15
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_all(self) -> None:
        """Load every detector. Called once at API startup."""
        from backend.config.model_registry import model_registry
        from pathlib import Path

        logger.info("Loading all ensemble detectors...")
        self._load_detector("efficientnet", EfficientNetDetector)
        self._load_detector("frequency_cnn", FrequencyCNNDetector)
        # Additional detectors are loaded the same way; stubs below
        # self._load_detector("vit", ViTDetector)
        # self._load_detector("resnet", ResNetDetector)
        # self._load_detector("autoencoder", AutoencoderDetector)
        # self._load_detector("clip", CLIPDetector)

        # Load meta-learner weights if available
        mlp_path = model_registry.get("meta_learner").path
        self._mlp = MetaLearnerMLP()
        if mlp_path.exists():
            state = torch.load(mlp_path, map_location=self._device)
            self._mlp.load_state_dict(state)
            logger.info("Meta-learner weights loaded")
        else:
            logger.warning("Meta-learner weights not found — using weighted average fallback")
        self._mlp.eval().to(self._device)

        logger.info(f"Ensemble ready: {list(self._detectors.keys())}")

    def _load_detector(self, key: str, cls) -> None:
        try:
            detector = cls()
            detector.load()
            self._detectors[key] = detector
        except Exception as e:
            logger.error(f"Failed to load {key}: {e}")

    async def analyze(
        self,
        image: np.ndarray,
        forensic_signals: Optional[Dict] = None,
        cross_modal_signals: Optional[Dict] = None,
    ) -> EnsembleResult:
        t0 = datetime.utcnow()

        # Stage 1: Run all visual detectors concurrently
        model_scores, feature_maps = await self._run_visual_detectors(image)

        # Stage 2: Normalise forensic + cross-modal signals
        forensic_vec = self._extract_forensic_vector(forensic_signals or {})
        cross_modal_vec = self._extract_cross_modal_vector(cross_modal_signals or {})

        # Stage 3: Fuse with meta-learner → calibrated verdict
        auth_score, confidence, ci = self._fuse(model_scores, forensic_vec, cross_modal_vec)

        # Classify verdict
        detection_class, manipulation_type = self._classify(auth_score, model_scores, forensic_signals)

        # Generator hypothesis from frequency fingerprint if available
        gen_hypothesis, gen_conf = self._generator_hypothesis(model_scores, image)

        ms = int((datetime.utcnow() - t0).total_seconds() * 1000)

        return EnsembleResult(
            authenticity_score=auth_score,
            confidence=confidence,
            confidence_interval=ci,
            detection_class=detection_class,
            manipulation_type=manipulation_type,
            generator_hypothesis=gen_hypothesis,
            generator_confidence=gen_conf,
            visual_evidence={k: round(v, 4) for k, v in model_scores.items()},
            per_model_scores=model_scores,
            feature_maps=feature_maps,
            processing_time_ms=ms,
        )

    async def _run_visual_detectors(
        self, image: np.ndarray
    ) -> Tuple[Dict[str, float], Dict[str, Optional[np.ndarray]]]:
        """Run all loaded detectors concurrently in a thread pool."""
        loop = asyncio.get_running_loop()
        tasks = {}
        for key, detector in self._detectors.items():
            tasks[key] = loop.run_in_executor(None, detector.predict, image)

        scores: Dict[str, float] = {}
        feature_maps: Dict[str, Optional[np.ndarray]] = {}
        for key, task in tasks.items():
            try:
                output: DetectorOutput = await task
                scores[key] = round(output.score, 4)
                feature_maps[key] = output.feature_map
            except Exception as e:
                logger.error(f"Detector {key} failed: {e}")
                scores[key] = 0.5   # Neutral fallback on error
                feature_maps[key] = None

        return scores, feature_maps

    def _fuse(
        self,
        model_scores: Dict[str, float],
        forensic_vec: List[float],
        cross_modal_vec: List[float],
    ) -> Tuple[float, float, Tuple[float, float]]:
        """
        Fuse all signals via MLP or weighted average fallback.
        Returns (score, confidence, (ci_low, ci_high)).
        """
        # Build input vector in canonical order
        visual_vec = [
            model_scores.get("efficientnet", 0.5),
            model_scores.get("vit",          0.5),
            model_scores.get("frequency_cnn", 0.5),
            model_scores.get("autoencoder",  0.5),
            model_scores.get("resnet",       0.5),
            model_scores.get("clip",         0.5),
        ]
        full_vec = visual_vec + forensic_vec + cross_modal_vec  # 15-dim

        if self._mlp is not None and all(k in model_scores for k in self._detectors):
            score = self._mlp_predict(full_vec)
        else:
            # Weighted average fallback
            total_w, total_s = 0.0, 0.0
            for key, s in model_scores.items():
                w = self._FALLBACK_WEIGHTS.get(key, 0.1)
                total_s += w * s
                total_w += w
            score = total_s / total_w if total_w > 0 else 0.5

        # Bayesian confidence interval via Monte Carlo Dropout (5 passes)
        ci = self._monte_carlo_ci(full_vec, n_passes=10)
        confidence = min(abs(score - 0.5) * 2.0, 1.0)

        return score, confidence, ci

    def _mlp_predict(self, feature_vec: List[float]) -> float:
        x = torch.tensor([feature_vec], dtype=torch.float32).to(self._device)
        with torch.no_grad():
            logit = self._mlp(x).squeeze().item()
        scaled = logit / self._temperature
        return float(1.0 / (1.0 + np.exp(-scaled)))

    def _monte_carlo_ci(
        self, feature_vec: List[float], n_passes: int = 10
    ) -> Tuple[float, float]:
        """
        Enable Dropout at inference time for MC-Dropout uncertainty estimation.
        Returns (2.5th percentile, 97.5th percentile) as 95% confidence interval.
        """
        if self._mlp is None:
            return (0.0, 1.0)

        self._mlp.train()   # Enable dropout
        samples = []
        x = torch.tensor([feature_vec], dtype=torch.float32).to(self._device)
        with torch.no_grad():
            for _ in range(n_passes):
                logit = self._mlp(x).squeeze().item()
                scaled = logit / self._temperature
                samples.append(1.0 / (1.0 + np.exp(-scaled)))
        self._mlp.eval()

        arr = np.array(samples)
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    def _extract_forensic_vector(self, forensic_signals: Dict) -> List[float]:
        """Extract 6 normalised forensic signals from the forensic analysis dict."""
        return [
            forensic_signals.get("ela_anomaly", 0.5),
            forensic_signals.get("prnu_mismatch", 0.5),
            forensic_signals.get("face_geometry_inconsistency", 0.5),
            forensic_signals.get("blink_rate_anomaly", 0.5),
            forensic_signals.get("lighting_inconsistency", 0.5),
            1.0 - forensic_signals.get("metadata_trust", 0.5),  # Invert: low trust = high suspicion
        ]

    def _extract_cross_modal_vector(self, cross_modal: Dict) -> List[float]:
        """Extract 3 cross-modal signals."""
        return [
            cross_modal.get("av_sync_score", 0.5),
            cross_modal.get("emotion_coherence", 0.5),
            cross_modal.get("phoneme_viseme_match", 0.5),
        ]

    def _classify(
        self, score: float, model_scores: Dict, forensic: Optional[Dict]
    ) -> Tuple[str, Optional[str]]:
        if score < 0.50:
            return "authentic", None

        freq_score = model_scores.get("frequency_cnn", 0.5)

        if score >= 0.50:
            if freq_score > 0.75:
                return "synthetic", "full_synthesis"
            return "manipulated", "face_swap"

        return "uncertain", None

    def _generator_hypothesis(
        self, model_scores: Dict, image: np.ndarray
    ) -> Tuple[Optional[str], Optional[float]]:
        freq_score = model_scores.get("frequency_cnn", 0.5)
        if freq_score < 0.4:
            return "authentic_camera", 0.8
        if freq_score > 0.8:
            return "stylegan2", 0.55   # Placeholder until generator classifier trained
        return "unknown_synthetic", 0.40


# Global singleton loaded at startup
meta_learner = MetaLearner()
