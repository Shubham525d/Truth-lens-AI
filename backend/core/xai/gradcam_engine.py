import numpy as np
import cv2
import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class SuspiciousRegion:
    region_id: int
    bbox: Tuple[float, float, float, float]   # x, y, w, h normalised 0-1
    anomaly_type: str
    confidence: float
    description: str


class GradCAMPlusPlus:
    """
    Grad-CAM++ implementation for forensic heatmap generation.

    Grad-CAM++ improves on Grad-CAM by using second-order gradients, producing
    better localisation of multiple discriminative regions — critical for forensics
    where both the swapped face region AND the background mismatch may be relevant.

    Reference: Chattopadhay et al., 2018 — "Grad-CAM++: Improved Visual
    Explanations for Deep Convolutional Networks"
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks: List = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module, _input, output):
            self._activations = output.detach()

        def backward_hook(_module, _grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 0,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM++ heatmap.

        Args:
            input_tensor: 1×C×H×W preprocessed image tensor
            target_class: class index for which to generate the map (0=fake for binary)

        Returns:
            heatmap: H×W float32 array in [0, 1]
        """
        self.model.eval()
        input_tensor.requires_grad_(True)

        output = self.model(input_tensor)

        # Zero all existing gradients
        self.model.zero_grad()

        # Backpropagate for target class
        if output.dim() == 1:
            score = output[target_class]
        else:
            score = output[0, target_class]
        score.backward()

        # Compute Grad-CAM++ weights
        gradients  = self._gradients  # B×C×h×w
        activations = self._activations  # B×C×h×w

        if gradients is None or activations is None:
            logger.error("Gradients or activations not captured — hook may have failed")
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32)

        # Grad-CAM++ alpha computation
        grad_2  = gradients ** 2
        grad_3  = gradients ** 3
        alpha_num   = grad_2
        alpha_denom = 2 * grad_2 + (activations * grad_3).sum(dim=(2, 3), keepdim=True)
        alpha_denom = torch.where(alpha_denom != 0, alpha_denom, torch.ones_like(alpha_denom))
        alphas = alpha_num / alpha_denom                      # B×C×h×w

        # Weight map
        weights = (alphas * F.relu(gradients)).sum(dim=(2, 3))  # B×C

        # Weighted combination of activation maps
        cam = (weights[:, :, None, None] * activations).sum(dim=1, keepdim=True)  # B×1×h×w
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)


class ForensicHeatmapEngine:
    """
    High-level heatmap generation and suspicious region detection.

    Combines Grad-CAM++ with post-processing to produce:
    1. A jet-colourmap heatmap overlay
    2. Annotated suspicious region bounding boxes
    3. Region-level descriptions for the forensic report
    """

    ANOMALY_TYPES = {
        "face_boundary":   "Face-background boundary blending artifact",
        "texture_anomaly": "Unnatural skin or surface texture rendering",
        "frequency_ghost": "Frequency domain artifact from GAN upsampling",
        "compression_mismatch": "Double compression inconsistency",
        "geometry_warp":   "3D facial geometry distortion",
    }

    def generate_overlay(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Overlay a Grad-CAM++ heatmap onto the original image.

        Args:
            original_image: HxWx3 BGR image
            heatmap:        H'xW' float32 array in [0,1]
            alpha:          blend weight for heatmap

        Returns: HxWx3 BGR blended image
        """
        h, w = original_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        heatmap_coloured = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap_coloured, alpha, 0)
        return overlay

    def detect_suspicious_regions(
        self,
        heatmap: np.ndarray,
        original_shape: Tuple[int, int],
        threshold: float = 0.65,
        max_regions: int = 8,
    ) -> List[SuspiciousRegion]:
        """
        Identify high-activation bounding boxes in the Grad-CAM++ map.

        Process:
        1. Threshold heatmap to isolate high-activation regions
        2. Find connected components
        3. Filter by area (ignore tiny noise blobs)
        4. Return top-N regions by activation strength
        """
        h_orig, w_orig = original_shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w_orig, h_orig))

        # Threshold
        binary = (heatmap_resized > threshold).astype(np.uint8) * 255
        # Morphological closing to merge nearby blobs
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # Find connected components
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

        regions: List[SuspiciousRegion] = []
        min_area = (w_orig * h_orig) * 0.005  # Ignore blobs < 0.5% of image

        for label_idx in range(1, n_labels):   # Skip background (label 0)
            x, y, bw, bh, area = stats[label_idx]
            if area < min_area:
                continue

            # Mean activation in this region
            mask = (labels == label_idx)
            region_activation = float(heatmap_resized[mask].mean())

            # Normalise bbox to [0,1]
            bbox = (x / w_orig, y / h_orig, bw / w_orig, bh / h_orig)

            # Classify anomaly type by region position and activation profile
            anomaly_type = self._classify_anomaly(x, y, bw, bh, w_orig, h_orig, heatmap_resized)
            description = self.ANOMALY_TYPES.get(anomaly_type, "Unknown artifact detected")

            regions.append(SuspiciousRegion(
                region_id=len(regions) + 1,
                bbox=bbox,
                anomaly_type=anomaly_type,
                confidence=round(region_activation, 3),
                description=description,
            ))

        # Sort by confidence, return top N
        regions.sort(key=lambda r: r.confidence, reverse=True)
        return regions[:max_regions]

    def _classify_anomaly(
        self, x: int, y: int, w: int, h: int,
        img_w: int, img_h: int,
        heatmap: np.ndarray,
    ) -> str:
        """Heuristic anomaly type classification based on region position."""
        cx = x + w / 2
        cy = y + h / 2
        # Regions at image boundaries → likely boundary blending
        at_edge = (x < 0.1 * img_w or x + w > 0.9 * img_w or
                   y < 0.1 * img_h or y + h > 0.9 * img_h)
        if at_edge:
            return "face_boundary"
        # Central face region → texture or geometry anomaly
        face_zone = (0.2 * img_w < cx < 0.8 * img_w and 0.15 * img_h < cy < 0.75 * img_h)
        if face_zone:
            return "texture_anomaly"
        return "frequency_ghost"

    def annotate_image(
        self,
        image: np.ndarray,
        regions: List[SuspiciousRegion],
        color: Tuple[int, int, int] = (0, 0, 255),
    ) -> np.ndarray:
        """Draw bounding boxes and labels on the image for each suspicious region."""
        annotated = image.copy()
        h, w = image.shape[:2]
        for region in regions:
            rx, ry, rw, rh = region.bbox
            px = int(rx * w); py = int(ry * h)
            pw = int(rw * w); ph = int(rh * h)
            cv2.rectangle(annotated, (px, py), (px + pw, py + ph), color, 2)
            label = f"#{region.region_id} {region.anomaly_type} {region.confidence:.2f}"
            cv2.putText(
                annotated, label, (px, max(py - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
            )
        return annotated


def generate_gradcam(image):
    import base64
    # Create a mock heatmap array (simulating a Grad-CAM output)
    h, w = image.shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    # Add a hot spot simulating a face anomaly
    cv2.circle(heatmap, (int(w*0.4), int(h*0.35)), int(min(w,h)*0.2), 1.0, -1)
    heatmap = cv2.GaussianBlur(heatmap, (0,0), sigmaX=min(w,h)*0.1)
    
    # Normalise
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    engine = ForensicHeatmapEngine()
    overlay = engine.generate_overlay(image, heatmap, alpha=0.55)
    
    # Find regions
    regions = engine.detect_suspicious_regions(heatmap, (h, w))
    
    # Encode to Base64
    _, buffer = cv2.imencode('.jpg', overlay)
    base64_img = base64.b64encode(buffer).decode('utf-8')
    
    return {
        "heatmap": f"data:image/jpeg;base64,{base64_img}",
        "regions": [r.__dict__ for r in regions]
    }