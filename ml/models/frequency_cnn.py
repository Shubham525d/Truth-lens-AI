import torch
import torch.nn as nn


class FrequencyCNN(nn.Module):

    def __init__(self, num_classes=2):
        super(FrequencyCNN, self).__init__()

        # =========================
        # CNN FEATURE EXTRACTOR
        # =========================
        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # =========================
        # GLOBAL POOLING
        # =========================
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # =========================
        # CLASSIFIER
        # =========================
        self.classifier = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(64, num_classes)
        )

    def extract_fft(self, x):

        # =========================
        # RGB TO GRAYSCALE
        # =========================
        gray = (
            0.2989 * x[:, 0:1] +
            0.5870 * x[:, 1:2] +
            0.1140 * x[:, 2:3]
        )

        # =========================
        # FFT
        # =========================
        fft = torch.fft.fft2(gray)

        # Shift low frequency to center (only spatial dims)
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))

        # Magnitude spectrum
        magnitude = torch.abs(fft_shift)

        # Log scaling
        magnitude = torch.log1p(magnitude)

        # Normalize
        magnitude = (
            magnitude - magnitude.mean(
                dim=[2, 3],
                keepdim=True
            )
        ) / (
            magnitude.std(
                dim=[2, 3],
                keepdim=True
            ) + 1e-8
        )

        return magnitude

    def forward(self, x):

        # =========================
        # EXTRACT FFT FEATURES
        # =========================
        x = self.extract_fft(x)

        # CNN
        x = self.features(x)

        # Pooling
        x = self.pool(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Classification
        x = self.classifier(x)

        return x