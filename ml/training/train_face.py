import os
import sys
import argparse
from pathlib import Path

BASE_DIR = str(Path(__file__).resolve().parents[2])
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from tqdm import tqdm
from ml.models.face_model import GlobalFaceModel
from ml.training.dataset_builder import get_dataloader


def train_face_model(epochs=10, batch_size=16, lr=1e-4, num_workers=0, pretrained=True):
    print("Initializing Global Face Model Training...")

    CSV_PATH = os.path.join(BASE_DIR, "dataset", "processed", "metadata", "train_metadata.csv")

    df = pd.read_csv(CSV_PATH)
    num_reals = len(df[df['label'] == 0])
    num_fakes = len(df[df['label'] == 1])
    pos_weight_val = num_reals / max(1, num_fakes)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32)
    print(f"Calculated pos_weight for BCEWithLogitsLoss: {pos_weight_val:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader = get_dataloader(
        CSV_PATH, BASE_DIR, modality='face', batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=(device.type == 'cuda'), drop_last=True
    )

    model = GlobalFaceModel(pretrained=pretrained)
    classifier = nn.Sequential(
        model,
        nn.Linear(512, 1)
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = optim.Adam(classifier.parameters(), lr=lr)

    for epoch in range(epochs):
        classifier.train()
        running_loss = 0.0

        for batch in tqdm(dataloader, desc=f"Face Epoch {epoch+1}/{epochs}"):
            inputs = batch['face'].to(device)
            labels = batch['label'].unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = classifier(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss / max(1, len(dataloader)):.4f}")

    print("Face Model pre-training complete. Saving checkpoint...")
    ckpt_dir = os.path.join(BASE_DIR, "ml", "models", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "face_model.pth"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Global Face Stream")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_face_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained
    )