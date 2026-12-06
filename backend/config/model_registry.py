from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional
from backend.config.settings import settings


@dataclass
class ModelEntry:
    name: str
    version: str
    path: Path
    input_size: int
    description: str
    loaded: bool = False
    error: Optional[str] = None


class ModelRegistry:
    """Central registry for all ML model paths and metadata."""

    def __init__(self):
        base = settings.model_registry_path
        self._registry: Dict[str, ModelEntry] = {
            "efficientnet": ModelEntry(
                name="EfficientNet-B7",
                version=settings.efficientnet_version,
                path=base / "efficientnet_deepfake.pth",
                input_size=300,
                description="Spatial artifact detection — face mesh distortions, boundary blending",
            ),
            "vit": ModelEntry(
                name="ViT-Large",
                version=settings.vit_version,
                path=base / "vit_large_deepfake.pth",
                input_size=224,
                description="Semantic global inconsistency — attention to impossible scene elements",
            ),
            "frequency_cnn": ModelEntry(
                name="Frequency-CNN",
                version=settings.frequency_cnn_version,
                path=base / "frequency_cnn.pth",
                input_size=224,
                description="FFT/DCT frequency domain — GAN upsampling peaks, diffusion residuals",
            ),
            "autoencoder": ModelEntry(
                name="Autoencoder",
                version=settings.autoencoder_version,
                path=base / "autoencoder_deepfake.pth",
                input_size=256,
                description="Reconstruction error anomaly detection — anomalous pixel regions",
            ),
            "resnet": ModelEntry(
                name="ResNet-152",
                version=settings.resnet_version,
                path=base / "resnet152_deepfake.pth",
                input_size=224,
                description="Texture forensics — skin texture, hair strand rendering artifacts",
            ),
            "clip": ModelEntry(
                name="CLIP-ViT-L/14",
                version=settings.clip_version,
                path=base / "clip_deepfake_head.pth",
                input_size=224,
                description="Zero-shot cross-generator generalization via CLIP embeddings",
            ),
            "meta_learner": ModelEntry(
                name="Meta-Learner MLP",
                version=settings.meta_learner_version,
                path=base / "meta_learner.pth",
                input_size=0,
                description="Stacking ensemble with calibrated uncertainty via temperature scaling",
            ),
            "generator_classifier": ModelEntry(
                name="Generator Fingerprint Classifier",
                version="v1.0",
                path=base / "generator_classifier.pth",
                input_size=380,
                description="Identifies which AI model generated the content (15+ generators)",
            ),
        }

    def get(self, key: str) -> ModelEntry:
        if key not in self._registry:
            raise KeyError(f"Model '{key}' not in registry")
        return self._registry[key]

    def all_entries(self) -> Dict[str, ModelEntry]:
        return dict(self._registry)

    def mark_loaded(self, key: str):
        self._registry[key].loaded = True

    def mark_error(self, key: str, error: str):
        self._registry[key].error = error

    def status_report(self) -> Dict:
        return {
            k: {
                "name": e.name,
                "version": e.version,
                "loaded": e.loaded,
                "path_exists": e.path.exists(),
                "error": e.error,
            }
            for k, e in self._registry.items()
        }


# Singleton
model_registry = ModelRegistry()
