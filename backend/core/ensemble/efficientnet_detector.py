import torch
import torch.nn as nn
import numpy as np
import cv2
import timm
from backend.core.ensemble.base_detector import BaseDetector, DetectorOutput
from backend.config.model_registry import model_registry
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

# ImageNet normalization
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class EfficientNetDetector(BaseDetector):
    """
    EfficientNet-B3 detector aligned with training checkpoint.

    Trained as 3-class classifier:
    class 0 = authentic
    class 1 = manipulated type A
    class 2 = manipulated type B

    Final fake score = probability(class1 + class2)
    """

    INPUT_SIZE = 300

    def __init__(self):
        super().__init__("efficientnet")
        self._temperature = 1.35

    def _build_model(self) -> nn.Module:
        backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )

        in_features = backbone.num_features  # 1536 for B3

        head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

        class EfficientNetDeepfake(nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head

            def forward(self, x):
                features = self.backbone(x)
                return self.head(features)

        return EfficientNetDeepfake(backbone, head)

    def load(self) -> None:
        entry = model_registry.get("efficientnet")
        self.model = self._build_model()

        if entry.path.exists():
            state = torch.load(entry.path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=True)
            logger.info(f"EfficientNet-B3 weights loaded from {entry.path}")
        else:
            logger.warning(
                f"EfficientNet weights not found at {entry.path}. "
                "Running with random initialisation."
            )

        self.to_eval()

        if hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model)
                logger.info("EfficientNet-B3 compiled with torch.compile()")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

        model_registry.mark_loaded("efficientnet")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(
            rgb,
            (self.INPUT_SIZE, self.INPUT_SIZE),
            interpolation=cv2.INTER_LANCZOS4,
        )

        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _MEAN) / _STD

        tensor = torch.from_numpy(arr.transpose(2, 0, 1))
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> DetectorOutput:
        if not self.is_loaded():
            raise RuntimeError("EfficientNetDetector.load() must be called first")

        tensor = self.preprocess(image)

        feature_map_holder = []

        def _hook(module, _input, output):
            feature_map_holder.append(output.detach().cpu().numpy())

        hook_handle = None

        try:
            last_block = list(self.model.backbone.blocks)[-1]
            hook_handle = last_block.register_forward_hook(_hook)
        except Exception:
            pass

        logits = self.model(tensor)

        if hook_handle:
            hook_handle.remove()

        probs = torch.softmax(logits, dim=1)

        # fake probability = class1 + class2
        calibrated_score = probs[0, 1:].sum().item()

        predicted_class = logits.argmax(dim=1).item()

        feature_map = feature_map_holder[0] if feature_map_holder else None
        confidence = float(torch.max(probs).item())

        return DetectorOutput(
            score=calibrated_score,
            confidence=confidence,
            feature_map=feature_map,
            metadata={
                "predicted_class": predicted_class,
                "probabilities": probs.cpu().numpy().tolist(),
                "input_size": self.INPUT_SIZE,
            },
        )
import torch
import torch.nn as nn
import numpy as np
import cv2
import timm
from backend.core.ensemble.base_detector import BaseDetector, DetectorOutput
from backend.config.model_registry import model_registry
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

# ImageNet normalization
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class EfficientNetDetector(BaseDetector):
    """
    EfficientNet-B3 detector aligned with training checkpoint.

    Trained as 3-class classifier:
    class 0 = authentic
    class 1 = manipulated type A
    class 2 = manipulated type B

    Final fake score = probability(class1 + class2)
    """

    INPUT_SIZE = 300

    def __init__(self):
        super().__init__("efficientnet")
        self._temperature = 1.35

    def _build_model(self) -> nn.Module:
        backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )

        in_features = backbone.num_features  # 1536 for B3

        head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

        class EfficientNetDeepfake(nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head

            def forward(self, x):
                features = self.backbone(x)
                return self.head(features)

        return EfficientNetDeepfake(backbone, head)

    def load(self) -> None:
        entry = model_registry.get("efficientnet")
        self.model = self._build_model()

        if entry.path.exists():
            state = torch.load(entry.path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=True)
            logger.info(f"EfficientNet-B3 weights loaded from {entry.path}")
        else:
            logger.warning(
                f"EfficientNet weights not found at {entry.path}. "
                "Running with random initialisation."
            )

        self.to_eval()

        if hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model)
                logger.info("EfficientNet-B3 compiled with torch.compile()")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

        model_registry.mark_loaded("efficientnet")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(
            rgb,
            (self.INPUT_SIZE, self.INPUT_SIZE),
            interpolation=cv2.INTER_LANCZOS4,
        )

        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _MEAN) / _STD

        tensor = torch.from_numpy(arr.transpose(2, 0, 1))
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> DetectorOutput:
        if not self.is_loaded():
            raise RuntimeError("EfficientNetDetector.load() must be called first")

        tensor = self.preprocess(image)

        feature_map_holder = []

        def _hook(module, _input, output):
            feature_map_holder.append(output.detach().cpu().numpy())

        hook_handle = None

        try:
            last_block = list(self.model.backbone.blocks)[-1]
            hook_handle = last_block.register_forward_hook(_hook)
        except Exception:
            pass

        logits = self.model(tensor)

        if hook_handle:
            hook_handle.remove()

        probs = torch.softmax(logits, dim=1)

        # fake probability = class1 + class2
        calibrated_score = probs[0, 1:].sum().item()

        predicted_class = logits.argmax(dim=1).item()

        feature_map = feature_map_holder[0] if feature_map_holder else None
        confidence = float(torch.max(probs).item())

        return DetectorOutput(
            score=calibrated_score,
            confidence=confidence,
            feature_map=feature_map,
            metadata={
                "predicted_class": predicted_class,
                "probabilities": probs.cpu().numpy().tolist(),
                "input_size": self.INPUT_SIZE,
            },
        )
detector = EfficientNetDetector()


def predict_image(image):

    if not detector.is_loaded():
        detector.load()

    prediction = detector.predict(image)

    return {

        "prediction": (
            "FAKE"
            if prediction.score > 0.5
            else "REAL"
        ),

        "confidence":
            round(prediction.score * 100, 2),

        "metadata":
            prediction.metadata
    }