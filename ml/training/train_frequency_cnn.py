import os
import sys
from pathlib import Path

# Add root directory to path so 'ml' module can be found
sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from tqdm import tqdm

from ml.models.frequency_cnn import FrequencyCNN


# =========================
# DEVICE
# =========================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# =========================
# CREATE SAVE DIRECTORY
# =========================
os.makedirs("saved_models", exist_ok=True)


# =========================
# TRANSFORMS
# =========================
# We use Crop instead of Resize. Resizing destroys high-frequency artifacts!
train_transform = transforms.Compose([
    transforms.RandomCrop((224, 224), pad_if_needed=True),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.CenterCrop((224, 224)),
    transforms.ToTensor()
])


# =========================
# DATASETS
# =========================
train_dataset = datasets.ImageFolder(
    root="ml/dataset/train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root="ml/dataset/val",
    transform=val_transform
)


# =========================
# DATALOADERS
# =========================
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# =========================
# MODEL
# =========================
model = FrequencyCNN(num_classes=2).to(device)


# =========================
# LOSS FUNCTION
# =========================
criterion = nn.CrossEntropyLoss()


# =========================
# OPTIMIZER
# =========================
optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)


# =========================
# TRAINING SETTINGS
# =========================
epochs = 10

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3,
    verbose=True
)

best_val_loss = float('inf')


# =========================
# TRAINING LOOP
# =========================
for epoch in range(epochs):

    print(f"\nEpoch {epoch + 1}/{epochs}")

    # TRAIN MODE
    model.train()

    running_loss = 0.0

    loop = tqdm(train_loader)

    for images, labels in loop:

        images = images.to(device)
        labels = labels.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

        # Progress bar
        loop.set_postfix(loss=loss.item())

    avg_train_loss = running_loss / len(train_loader)

    print(f"Training Loss: {avg_train_loss:.4f}")


    # =========================
    # VALIDATION
    # =========================
    model.eval()

    correct = 0
    total = 0

    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    avg_val_loss = val_loss / len(val_loader)

    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")

    scheduler.step(avg_val_loss)

    # Save checkpoint if validation loss improved
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(
            model.state_dict(),
            "saved_models/frequency_cnn.pth"
        )
        print("Validation loss improved. Model checkpoint saved.")
    else:
        print(f"Validation loss did not improve from {best_val_loss:.4f}")


# =========================
# SAVE MODEL
# =========================
model_path = "saved_models/frequency_cnn.pth"

torch.save(
    model.state_dict(),
    model_path
)

print("\nTraining Complete")

print(f"Model saved to: {model_path}")