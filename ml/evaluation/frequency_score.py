import cv2
import numpy as np


def get_frequency_score(image_path):


    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return 0.5

    fft = np.fft.fft2(img)
    fft_shift = np.fft.fftshift(fft)

    magnitude = np.abs(fft_shift)

    magnitude = np.log1p(magnitude)

    h, w = magnitude.shape
    center_h, center_w = h // 2, w // 2

    radius = min(h, w) // 8

    mask = np.ones((h, w), dtype=np.uint8)

    cv2.circle(
        mask,
        (center_w, center_h),
        radius,
        0,
        -1
    )

    high_freq = magnitude * mask

    score = np.mean(high_freq)

    normalized = np.clip(score / 5.0, 0, 1)

    return float(normalized)
from backend.core.ensemble.frequency_cnn import detector


def predict_frequency(image):

    import cv2
    import numpy as np

    # If path string is passed
    if isinstance(image, str):
        image_path = image
        image = cv2.imread(image_path)
    else:
        image_path = None

    # Simple FFT score
    freq_score = (
        get_frequency_score(image_path)
        if image_path is not None
        else 0.5
    )

    # Load detector
    if not detector.is_loaded():
        detector.load()

    prediction = detector.predict(image)

    feature_map = prediction.feature_map

    # Fallback if feature map missing
    if feature_map is not None:
        anomaly_strength = float(
            np.mean(feature_map)
        )
    else:
        anomaly_strength = freq_score

    return {

        "prediction": (
            "FAKE"
            if prediction.score > 0.5
            else "REAL"
        ),

        "confidence":
            round(prediction.score * 100, 2),

        "frequency_score":
            round(anomaly_strength * 100, 2),

        "anomaly_map":
            feature_map,

        "metadata":
            prediction.metadata
    }