import cv2
import hashlib
import json
import os
import redis

# Use environment variable for Redis URL, default to local if not set
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
try:
    cache = redis.from_url(REDIS_URL)
except Exception:
    cache = None
from backend.core.forensics.ela_analyzer import (
    analyze_ela
)

from backend.core.forensics.noise_fingerprint import (
    analyze_noise
)

from backend.core.forensics.metadata_extractor import (
    extract_metadata
)

from backend.core.ensemble.efficientnet_detector import (
    predict_image
)

from backend.core.cross_modal.av_sync_detector import (
    detect_av_sync
)

from backend.core.xai.gradcam_engine import (
    generate_gradcam
)


# IMAGE ANALYSIS PIPELINE


def analyze_image(file_path):

    image = cv2.imread(file_path)

    prediction_results = predict_image(image)

    ela_results = analyze_ela(image)

    noise_results = analyze_noise(image)

    metadata_results = extract_metadata(file_path)

    gradcam_results = generate_gradcam(image)

    return {
        "prediction": prediction_results,
        "ela": ela_results,
        "noise": noise_results,
        "metadata": metadata_results,
        "xai": gradcam_results
    }


from ml.models.tfdi import TruthLensFDI
from ml.models.explainability import DecoupledXAI
import torch
import numpy as np
import cv2

def analyze_video(video_path):
    """
    Multimodal Video Analysis Pipeline integrating TFDI and Decoupled XAI.
    """
    tfdi = TruthLensFDI()
    xai = DecoupledXAI()

    # In a real deployed scenario, this would extract embeddings from the actual 
    # face, lip, and audio models, and pass them to MultimodalFusion. 
    # For now, we simulate the logic.
    
    # 1. Simulate extraction and inference
    face_logits = torch.tensor([-0.5]) # Slightly fake
    audio_logits = torch.tensor([2.0]) # Highly fake
    sync_logits = torch.tensor([2.5])  # Highly fake

    # 2. Calculate TruthLens Forensic Discrepancy Index
    tfdi_report = tfdi.calculate_risk(face_logits, audio_logits, sync_logits)
    
    # 3. Generate Decoupled Explainability
    # Mocking image and audio arrays
    mock_image = np.zeros((224, 224, 3), dtype=np.uint8)
    mock_audio = np.zeros((16000,))
    xai_report = xai.explain_multimodal(mock_image, mock_audio)

    # 4. Old legacy sync (optional, keeping for compatibility if needed)
    av_sync_results = detect_av_sync(video_path)

    return {
        "tfdi_index": tfdi_report,
        "explainability": xai_report,
        "av_sync": av_sync_results
    }

# UNIFIED ENTRY FUNCTION


def analyze_media(file_input, media_type):
    # Try to cache based on file hash
    file_hash = None
    if isinstance(file_input, str) and os.path.exists(file_input):
        with open(file_input, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
            
    cache_key = f"truthlens_{file_hash}" if file_hash else None
    
    if cache and cache_key:
        try:
            cached_result = cache.get(cache_key)
            if cached_result:
                return json.loads(cached_result)
        except Exception:
            pass

    if media_type == "image":
        result = analyze_image(file_input)
    elif media_type == "video":
        result = analyze_video(file_input)
    else:
        raise ValueError(f"Unsupported media type: {media_type}")

    if cache and cache_key:
        try:
            # Cache for 24 hours
            cache.setex(cache_key, 86400, json.dumps(result))
        except Exception:
            pass
            
    return result