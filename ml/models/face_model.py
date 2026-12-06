import torch
import torch.nn as nn
import timm

class GlobalFaceModel(nn.Module):
    def __init__(self, embed_dim=512, pretrained=True):
        super(GlobalFaceModel, self).__init__()
        self.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=pretrained, num_classes=0)
        
        # EfficientNetV2-S outputs 1280 features
        self.projector = nn.Sequential(
            nn.Linear(1280, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, embed_dim)
        )
        
    def forward(self, x):
        # x shape: (Batch, 3, 224, 224)
        features = self.backbone(x)
        embeddings = self.projector(features)
        return embeddings

if __name__ == "__main__":
    model = GlobalFaceModel()
    dummy_input = torch.randn(2, 3, 224, 224)
    out = model(dummy_input)
    print("Face model output shape:", out.shape)
