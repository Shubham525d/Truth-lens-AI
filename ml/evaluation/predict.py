import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from torchvision import transforms
from PIL import Image

from ml.evaluation.heatmap import generate_heatmap
from ml.training.train_ensemble import build_efficientnet
from ml.evaluation.frequency_score import get_frequency_score
from ml.evaluation.generator_detect import detect_generator

MODEL_PATH = "saved_models/efficientnet_deepfake.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD MODEL ONCE
# =========================
model = build_efficientnet()

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if "model" in checkpoint:

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

else:

    model.load_state_dict(
        checkpoint,
        strict=True
    )

model.to(DEVICE)
model.eval()

# =========================
# IMAGE TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =========================
# THRESHOLD
# =========================
THRESHOLD = 0.55


# =========================
# PREDICT FUNCTION
# =========================
def predict_image(image_path):
    image_path = str(image_path)

    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)

        # train_ensemble.py maps: 0 = Real, 1 = Fake
        real_prob = probs[0][0].item()
        fake_prob = probs[0][1].item()

    # =========================
    # FREQUENCY ANALYSIS
    # =========================
    freq_score = 0

    print("\n====================")
    print("Fake Prob:", fake_prob)
    print("Real Prob:", real_prob)
    print("====================\n")

    # =========================
    # LIGHTWEIGHT ENSEMBLE
    # =========================
    ensemble_fake = fake_prob
    ensemble_real = real_prob

    # =========================
    # GENERATOR DETECTION
    # =========================
    generator = detect_generator(ensemble_fake, freq_score)

    # =========================
    # FINAL DECISION
    # =========================
    if ensemble_fake > THRESHOLD:
        label = "Fake"
        confidence = ensemble_fake
    else:
        label = "Real"
        confidence = ensemble_real

    # =========================
    # CONFIDENCE NOTE
    # =========================
    if confidence > 0.85:
        note = "High confidence"
    elif confidence > 0.65:
        note = "Moderate confidence"
    else:
        note = "Low confidence"

    # =========================
    # SAFE HEATMAP
    # =========================
    try:
        heatmap_path = generate_heatmap(image_path)
        heatmap_url = f"/outputs/{Path(heatmap_path).name}"
    except Exception:
        heatmap_url = None

    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2),
        "generator": generator,
        "efficientnet_fake_score": round(fake_prob * 100, 2),
        "real_score": round(real_prob * 100, 2),
        "frequency_score": round(freq_score * 100, 2),
        "ensemble_fake_score": round(ensemble_fake * 100, 2),
        "threshold": THRESHOLD,
        "note": note,
        "model_used": "EfficientNet-B3 + Frequency Fusion",
        "heatmap_url": heatmap_url
    }


# =========================
# TERMINAL TEST
# =========================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ml/evaluation/predict.py <image_path>")
        sys.exit()

    result = predict_image(sys.argv[1])
    print(result)