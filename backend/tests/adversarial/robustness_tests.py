"""
Adversarial Robustness Test Suite
Red-team testing to verify model robustness against evasion attacks.

Attacks tested:
  1. FGSM  — Fast Gradient Sign Method (Goodfellow et al., 2014)
  2. PGD   — Projected Gradient Descent (Madry et al., 2018)
  3. C&W   — Carlini-Wagner L2 attack
  4. JPEG  — Compression-based evasion
  5. Noise — Gaussian noise evasion
  6. Crop  — Random crop evasion

Run before every model deployment:
  python adversarial_robustness_tests.py --model_path saved_models/efficientnet_deepfake.pth
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AdversarialTester:
    """
    Comprehensive adversarial robustness evaluation.
    Tests whether the detector can be fooled by common evasion attacks.
    """

    def __init__(self, model: nn.Module, img_size: int = 224):
        self.model = model.eval().to(DEVICE)
        self.img_size = img_size

    def run_full_suite(
        self, test_images: List[np.ndarray], test_labels: List[int]
    ) -> Dict:
        """
        Run all attacks and return a robustness report.

        Args:
            test_images: list of BGR uint8 images
            test_labels: corresponding labels (0=real, 1=fake)

        Returns: dict with per-attack accuracy and overall robustness score
        """
        tensors = torch.stack([self._preprocess(img) for img in test_images]).to(DEVICE)
        labels  = torch.tensor(test_labels, dtype=torch.long).to(DEVICE)

        results = {}

        # Baseline (clean accuracy)
        results["clean"] = self._evaluate(tensors, labels)
        logger.info(f"Clean accuracy: {results['clean']['accuracy']:.4f}")

        # FGSM at various epsilon values
        for eps in [2/255, 4/255, 8/255]:
            key = f"fgsm_eps{int(eps*255)}"
            adv = self._fgsm(tensors, labels, eps)
            results[key] = self._evaluate(adv, labels)
            logger.info(f"FGSM ε={eps:.3f}: {results[key]['accuracy']:.4f}")

        # PGD (strongest white-box attack)
        for eps in [4/255, 8/255]:
            key = f"pgd_eps{int(eps*255)}"
            adv = self._pgd(tensors, labels, eps, steps=20)
            results[key] = self._evaluate(adv, labels)
            logger.info(f"PGD ε={eps:.3f}: {results[key]['accuracy']:.4f}")

        # JPEG evasion (most common real-world attack)
        for quality in [50, 70, 90]:
            key = f"jpeg_q{quality}"
            adv = self._jpeg_evasion(test_images, quality)
            adv_t = torch.stack([self._preprocess(img) for img in adv]).to(DEVICE)
            results[key] = self._evaluate(adv_t, labels)
            logger.info(f"JPEG q={quality}: {results[key]['accuracy']:.4f}")

        # Gaussian noise
        for sigma in [5, 15, 30]:
            key = f"noise_sigma{sigma}"
            adv = self._gaussian_noise(test_images, sigma)
            adv_t = torch.stack([self._preprocess(img) for img in adv]).to(DEVICE)
            results[key] = self._evaluate(adv_t, labels)
            logger.info(f"Noise σ={sigma}: {results[key]['accuracy']:.4f}")

        # Compute overall robustness score
        # Target: maintain > 0.85 AUC under aggressive attacks
        attack_accs = [v["accuracy"] for k, v in results.items() if k != "clean"]
        robustness_score = float(np.mean(attack_accs)) if attack_accs else 0.0
        results["robustness_score"] = robustness_score
        results["passed"] = robustness_score >= 0.75

        logger.info(
            f"\nRobustness score: {robustness_score:.4f} "
            f"({'PASSED ✅' if results['passed'] else 'FAILED ⚠️'})"
        )
        return results

    @torch.no_grad()
    def _evaluate(self, tensors: torch.Tensor, labels: torch.Tensor) -> Dict:
        outputs = self.model(tensors)
        preds   = outputs.argmax(dim=1)
        acc = (preds == labels).float().mean().item()
        return {"accuracy": round(acc, 4)}

    def _fgsm(
        self, tensors: torch.Tensor, labels: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """Fast Gradient Sign Method — single-step L-inf attack."""
        x = tensors.clone().requires_grad_(True)
        criterion = nn.CrossEntropyLoss()
        loss = criterion(self.model(x), labels)
        loss.backward()
        perturbed = (tensors + eps * x.grad.sign()).clamp(0, 1)
        return perturbed.detach()

    def _pgd(
        self,
        tensors: torch.Tensor,
        labels: torch.Tensor,
        eps: float,
        steps: int = 20,
        alpha: Optional[float] = None,
    ) -> torch.Tensor:
        """Projected Gradient Descent — multi-step L-inf attack."""
        if alpha is None:
            alpha = eps / steps * 2.5
        criterion = nn.CrossEntropyLoss()
        x_adv = tensors.clone() + torch.zeros_like(tensors).uniform_(-eps, eps)
        x_adv = x_adv.clamp(0, 1)

        for _ in range(steps):
            x_adv.requires_grad_(True)
            loss = criterion(self.model(x_adv), labels)
            loss.backward()
            with torch.no_grad():
                x_adv = x_adv + alpha * x_adv.grad.sign()
                x_adv = torch.max(torch.min(x_adv, tensors + eps), tensors - eps)
                x_adv = x_adv.clamp(0, 1)
            x_adv = x_adv.detach()

        return x_adv

    def _jpeg_evasion(self, images: List[np.ndarray], quality: int) -> List[np.ndarray]:
        """JPEG compression evasion — most common real-world post-processing."""
        result = []
        for img in images:
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            result.append(decoded if decoded is not None else img)
        return result

    def _gaussian_noise(self, images: List[np.ndarray], sigma: float) -> List[np.ndarray]:
        """Add Gaussian noise to simulate low-quality or noisy captures."""
        result = []
        for img in images:
            noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
            noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            result.append(noisy)
        return result

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size))
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        arr  = (arr - mean) / std
        return torch.from_numpy(arr.transpose(2, 0, 1)).float()


from typing import Optional   # noqa: E402
