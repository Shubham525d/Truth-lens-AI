import torch
import torch.nn as nn
import torchvision.models.video as video_models

class LocalLipModel(nn.Module):
    def __init__(self, embed_dim=256, pretrained=True):
        super(LocalLipModel, self).__init__()
        # 3D ResNet-18 for spatiotemporal lip motion
        weights = video_models.R3D_18_Weights.DEFAULT if pretrained else None
        self.backbone = video_models.r3d_18(weights=weights)
        
        # Replace fully connected layer
        # Output of r3d_18 avgpool is 512
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        self.projector = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, embed_dim)
        )

    def forward(self, x):
        # x shape: (Batch, Channels, Frames, Height, Width) -> (B, 3, T, H, W)
        features = self.backbone(x)
        embeddings = self.projector(features)
        return embeddings

if __name__ == "__main__":
    model = LocalLipModel()
    # Dummy input: Batch=2, Channels=3, Frames=16, H=112, W=112
    dummy_input = torch.randn(2, 3, 16, 112, 112)
    out = model(dummy_input)
    print("Lip model output shape:", out.shape)
