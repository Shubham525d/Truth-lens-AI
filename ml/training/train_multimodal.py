import os
import sys
import json
import random
import argparse
from pathlib import Path

BASE_DIR = str(Path(__file__).resolve().parents[2])
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score
from ml.models.face_model import GlobalFaceModel
from ml.models.lip_model import LocalLipModel
from ml.models.audio_model import AudioModel
from ml.models.multimodal_fusion import MultimodalFusion
from ml.training.dataset_builder import get_dataloader


def evaluate_multimodal(face_model, lip_model, audio_model, fusion_model, val_loader, criterion_bin, criterion_multi, device):
    face_model.eval()
    lip_model.eval()
    audio_model.eval()
    fusion_model.eval()

    val_loss = 0.0
    bin_probs, bin_targets = [], []
    multi_preds, multi_targets = [], []

    with torch.no_grad():
        for batch in val_loader:
            labels_bin = batch['label'].unsqueeze(1).to(device)
            labels_multi = batch['manip_type'].to(device)
            face_in = batch['face'].to(device)
            lip_in = batch['lip'].to(device)
            audio_in = batch['audio'].to(device)

            f_emb = face_model(face_in)
            l_emb = lip_model(lip_in)
            a_emb = audio_model(audio_in)
            _, logits_bin, logits_multi = fusion_model(f_emb, l_emb, a_emb)

            loss = criterion_bin(logits_bin, labels_bin) + criterion_multi(logits_multi, labels_multi)
            val_loss += loss.item()

            probs = torch.sigmoid(logits_bin).squeeze(1).cpu().numpy()
            bin_probs.extend(np.atleast_1d(probs).tolist())
            bin_targets.extend(batch['label'].numpy().tolist())

            multi_preds.extend(logits_multi.argmax(dim=1).cpu().numpy().tolist())
            multi_targets.extend(labels_multi.cpu().numpy().tolist())

    bin_probs_arr = np.array(bin_probs)
    bin_targets_arr = np.array(bin_targets)
    bin_preds_arr = (bin_probs_arr >= 0.5).astype(int)

    val_bin_acc = float((bin_preds_arr == bin_targets_arr).mean()) if len(bin_targets_arr) else 0.0
    val_auc = float(roc_auc_score(bin_targets_arr, bin_probs_arr)) if len(set(bin_targets)) > 1 else 0.0
    val_f1 = float(f1_score(bin_targets_arr, bin_preds_arr, zero_division=0))
    val_multi_acc = float((np.array(multi_preds) == np.array(multi_targets)).mean()) if len(multi_targets) else 0.0

    return {
        "val_loss": val_loss / max(1, len(val_loader)),
        "val_bin_acc": val_bin_acc,
        "val_auc": val_auc,
        "val_f1": val_f1,
        "val_multi_acc": val_multi_acc
    }


def train_multimodal_fusion(epochs=20, batch_size=8, lr=5e-5, num_workers=0, pretrained=True, use_amp=False):
    print("Initializing Multimodal Fusion Training with Tri-Track Stochastic Modality Gating...")

    TRAIN_CSV = os.path.join(BASE_DIR, "dataset", "processed", "metadata", "train_metadata.csv")
    VAL_CSV = os.path.join(BASE_DIR, "dataset", "processed", "metadata", "val_metadata.csv")
    ckpt_dir = os.path.join(BASE_DIR, "ml", "models", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    df = pd.read_csv(TRAIN_CSV)
    num_reals = len(df[df['label'] == 0])
    num_fakes = len(df[df['label'] == 1])
    pos_weight_val = num_reals / max(1, num_fakes)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32)
    print(f"Train samples: {len(df)} | Real: {num_reals} | Fake: {num_fakes} | pos_weight: {pos_weight_val:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | batch_size={batch_size} | num_workers={num_workers} | AMP={use_amp}")

    train_loader = get_dataloader(
        TRAIN_CSV, BASE_DIR, modality='all', batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=(device.type == 'cuda'), drop_last=True
    )
    val_loader = None
    if os.path.exists(VAL_CSV):
        val_loader = get_dataloader(
            VAL_CSV, BASE_DIR, modality='all', batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=(device.type == 'cuda'), drop_last=False
        )

    # Initialize Backbones
    face_model = GlobalFaceModel(pretrained=pretrained).to(device)
    lip_model = LocalLipModel(pretrained=pretrained).to(device)
    audio_model = AudioModel().to(device)
    fusion_model = MultimodalFusion().to(device)

    # Auto-load unimodal pre-trained checkpoints if available
    for name, mod in [("face_model.pth", face_model), ("lip_model.pth", lip_model), ("audio_model.pth", audio_model)]:
        p = os.path.join(ckpt_dir, name)
        if os.path.exists(p):
            mod.load_state_dict(torch.load(p, map_location=device))
            print(f"Loaded pre-trained checkpoint: {p}")

    criterion_bin = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    criterion_multi = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        list(face_model.parameters()) +
        list(lip_model.parameters()) +
        list(audio_model.parameters()) +
        list(fusion_model.parameters()),
        lr=lr
    )
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_auc = -1.0
    history = []

    for epoch in range(epochs):
        face_model.train()
        lip_model.train()
        audio_model.train()
        fusion_model.train()
        running_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            labels_bin = batch['label'].unsqueeze(1).to(device)
            labels_multi = batch['manip_type'].to(device)

            face_in = batch['face'].to(device)
            lip_in = batch['lip'].to(device)
            audio_in = batch['audio'].to(device)

            # Tri-Track Stochastic Modality Gating
            # 60% Multimodal, 20% Audio-Only, 20% Video-Only
            gate = random.random()
            if gate < 0.2:
                face_in = torch.zeros_like(face_in)
                lip_in = torch.zeros_like(lip_in)
            elif gate < 0.4:
                audio_in = torch.zeros_like(audio_in)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                f_emb = face_model(face_in)
                l_emb = lip_model(lip_in)
                a_emb = audio_model(audio_in)
                _, logits_bin, logits_multi = fusion_model(f_emb, l_emb, a_emb)

                loss_bin = criterion_bin(logits_bin, labels_bin)
                loss_multi = criterion_multi(logits_multi, labels_multi)
                loss = loss_bin + loss_multi

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        avg_train_loss = running_loss / max(1, len(train_loader))
        epoch_record = {"epoch": epoch + 1, "train_loss": round(avg_train_loss, 4)}

        msg = f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_train_loss:.4f}"

        if val_loader is not None and len(val_loader) > 0:
            val_metrics = evaluate_multimodal(
                face_model, lip_model, audio_model, fusion_model,
                val_loader, criterion_bin, criterion_multi, device
            )
            epoch_record.update({k: round(v, 4) for k, v in val_metrics.items()})
            msg += (
                f" | Val Loss: {val_metrics['val_loss']:.4f}"
                f" | Val Acc: {val_metrics['val_bin_acc']:.4f}"
                f" | Val AUC: {val_metrics['val_auc']:.4f}"
                f" | Manip Acc: {val_metrics['val_multi_acc']:.4f}"
            )

            if val_metrics['val_auc'] >= best_val_auc:
                best_val_auc = val_metrics['val_auc']
                torch.save({
                    'epoch': epoch + 1,
                    'face_model': face_model.state_dict(),
                    'lip_model': lip_model.state_dict(),
                    'audio_model': audio_model.state_dict(),
                    'fusion_model': fusion_model.state_dict(),
                    'val_metrics': val_metrics
                }, os.path.join(ckpt_dir, "best_multimodal_model.pth"))
                msg += " [BEST SAVED]"

        print(msg)
        history.append(epoch_record)

        # Save per-epoch checkpoint for crash recovery
        torch.save({
            'epoch': epoch + 1,
            'face_model': face_model.state_dict(),
            'lip_model': lip_model.state_dict(),
            'audio_model': audio_model.state_dict(),
            'fusion_model': fusion_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'loss': avg_train_loss
        }, os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch+1}.pth"))

    with open(os.path.join(ckpt_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Multimodal Fusion training complete. Saving final weights...")
    torch.save(fusion_model.state_dict(), os.path.join(ckpt_dir, "multimodal_fusion.pth"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TruthLens AI Multimodal Fusion")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision (recommended on cluster GPUs)")
    args = parser.parse_args()

    train_multimodal_fusion(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        use_amp=args.amp
    )
