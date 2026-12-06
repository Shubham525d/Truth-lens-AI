import argparse
import json
import time

import logging

def get_logger(name):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    return logging.getLogger(name)
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms



logger = get_logger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
NUM_CLASSES = 2
CLASS_NAMES = ["real", "fake"]


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce_loss = nn.functional.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()


class DeepfakeDataset(Dataset):
    def __init__(self, root_dir: Path, transform, phase: int = 1, augment_compression: bool = False):
        self.samples: List[Tuple[Path, int]] = []
        self.transform = transform
        self.phase = phase
        self.augment_compression = augment_compression

        for label_idx, cls in enumerate(CLASS_NAMES):
            cls_dir = root_dir / cls
            if not cls_dir.exists():
                logger.warning(f"Missing class directory: {cls_dir}")
                continue

            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                self.samples.extend([(p, label_idx) for p in cls_dir.glob(ext)])

        logger.info(f"Loaded {len(self.samples)} samples from {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Corrupt image detected: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.augment_compression and self.phase >= 2:
            image = self._simulate_compression(image)

        if self.transform:
            image = self.transform(image)

        return image, label

    def _simulate_compression(self, image):
        quality = np.random.randint(70, 96)
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", img_bgr, encode_params)
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    def get_class_weights(self):
        counts = np.zeros(NUM_CLASSES)
        for _, label in self.samples:
            counts[label] += 1
        weights = 1.0 / (counts + 1e-8)
        return torch.tensor(weights / weights.sum(), dtype=torch.float32)



def make_transforms(img_size, is_train, phase):
    ops = [
        transforms.ToPILImage(),
        transforms.Resize(img_size + 32),
    ]

    if is_train:
        ops.append(transforms.RandomCrop(img_size))
        ops.append(transforms.RandomHorizontalFlip(p=0.5))

        if phase >= 2:
            ops.extend([
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.RandomGrayscale(p=0.05),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])

        if phase >= 3:
            ops.append(transforms.RandomRotation(8))

        if phase >= 4:
            ops.append(transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)))
    else:
        ops.append(transforms.CenterCrop(img_size))

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    return transforms.Compose(ops)



def build_efficientnet(num_classes=NUM_CLASSES):
    import timm

    model = timm.create_model("efficientnet_b3", pretrained=True, num_classes=0, global_pool="avg")

    head = nn.Sequential(
        nn.Linear(model.num_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(512, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, num_classes),
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = model
            self.head = head

        def forward(self, x):
            return self.head(self.backbone(x))

    return Model()



def build_resnet(num_classes=NUM_CLASSES):
    import torchvision.models as tvm

    m = tvm.resnet152(weights=tvm.ResNet152_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(
        nn.Linear(m.fc.in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return m


MODEL_BUILDERS = {
    "efficientnet": (build_efficientnet, 300),
    "resnet": (build_resnet, 224),
}



def _pgd_attack(model, images, labels, eps=8 / 255, steps=5):
    delta = torch.zeros_like(images).uniform_(-eps, eps).to(DEVICE)
    delta.requires_grad_(True)
    criterion = nn.CrossEntropyLoss()
    step_size = eps / steps * 2.5

    for _ in range(steps):
        model.zero_grad()
        loss = criterion(model(images + delta), labels)
        loss.backward()

        with torch.no_grad():
            delta.data = (delta + step_size * delta.grad.sign()).clamp(-eps, eps)
            delta.data = torch.clamp(images + delta.data, 0, 1) - images

        delta.grad.zero_()

    return (images + delta.detach()).clamp(0, 1)



def train_epoch(model, loader, optimizer, criterion, phase, use_adversarial=False):
    model.train()
    scaler = torch.amp.GradScaler("cuda")
    total_loss, correct, total = 0, 0, 0
    all_probs, all_labels = [], []

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        if use_adversarial and phase >= 4 and batch_idx % 2 == 0:
            images = _pgd_attack(model, images, labels)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

    bin_labels = [1 if l > 0 else 0 for l in all_labels]
    bin_scores = [1 - p[0] for p in all_probs]
    auc = roc_auc_score(bin_labels, bin_scores) if len(set(bin_labels)) > 1 else 0.5

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "auc": auc,
    }


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_probs, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

    bin_labels = [1 if l > 0 else 0 for l in all_labels]
    bin_scores = [1 - p[0] for p in all_probs]

    auc = roc_auc_score(bin_labels, bin_scores) if len(set(bin_labels)) > 1 else 0.5
    ap = average_precision_score(bin_labels, bin_scores) if len(set(bin_labels)) > 1 else 0.5

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "auc": auc,
        "ap": ap,
    }



def calibrate_temperature(model, val_loader):
    temperature = nn.Parameter(torch.tensor(1.5, device=DEVICE))
    optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    logits_all, labels_all = [], []

    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            logits_all.append(model(images.to(DEVICE)))
            labels_all.append(labels.to(DEVICE))

    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)

    def closure():
        optimizer.zero_grad()
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    return max(0.5, min(float(temperature.item()), 5.0))



def train_model(model_key, data_dir, phases, epochs_per_phase, batch_size, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    builder_fn, img_size = MODEL_BUILDERS[model_key]
    model = builder_fn().to(DEVICE)

    weights_path = output_dir / f"{model_key}_deepfake.pth"
    best_auc = 0.0
    all_metrics = {}

    for phase in phases:
        logger.info(f"Phase {phase}")

        train_ds = DeepfakeDataset(
            data_dir / "train",
            make_transforms(img_size, True, phase),
            phase,
            phase >= 2,
        )

        val_ds = DeepfakeDataset(
            data_dir / "val",
            make_transforms(img_size, False, phase),
            phase,
            False,
        )

        if len(train_ds.samples) == 0:
            raise ValueError("Training dataset empty")

        sample_weights = [train_ds.get_class_weights()[label].item() for _, label in train_ds.samples]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=4,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        lr = {1: 1e-3, 2: 5e-4, 3: 2e-4, 4: 5e-5}[phase]
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_per_phase)
        criterion = FocalLoss(gamma=2.0, alpha=0.25)

        for epoch in range(epochs_per_phase):
            start = time.time()

            train_metrics = train_epoch(model, train_loader, optimizer, criterion, phase, phase >= 4)
            val_metrics = evaluate(model, val_loader, criterion)

            scheduler.step()

            logger.info(
                f"P{phase} E{epoch+1}: train auc={train_metrics['auc']:.4f} | val auc={val_metrics['auc']:.4f} | {round(time.time()-start,1)}s"
            )

            if val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                torch.save(model.state_dict(), weights_path)

        all_metrics[f"phase_{phase}"] = {
            "train": train_metrics,
            "val": val_metrics,
        }

    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))

    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    temperature = calibrate_temperature(model, val_loader)

    summary = {
        "model": model_key,
        "best_auc": best_auc,
        "temperature": temperature,
        "metrics": all_metrics,
    }

    with open(output_dir / f"{model_key}_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="efficientnet", choices=["efficientnet", "resnet", "all"])
    parser.add_argument("--data_dir", type=Path, default="ml/dataset")
    parser.add_argument("--phases", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--epochs_per_phase", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, default="./saved_models")

    args = parser.parse_args()

    keys = list(MODEL_BUILDERS.keys()) if args.model == "all" else [args.model]

    for key in keys:
        train_model(
            key,
            args.data_dir,
            args.phases,
            args.epochs_per_phase,
            args.batch_size,
            args.output_dir,
        )
