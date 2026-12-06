import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

class AudioModel(nn.Module):
    def __init__(self, embed_dim=768):
        super(AudioModel, self).__init__()
        # Wav2Vec2 base model. We initialize without pretrained weights for fast testing
        self.backbone = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
        
        # We want to freeze the feature extractor to save memory during early training phases
        self.backbone.feature_extractor._freeze_parameters()

        # The output of wav2vec2 is sequence of embeddings (B, T, 768)
        # We will use an attention pooling or mean pooling to get a fixed size vector
        self.projector = nn.Sequential(
            nn.Linear(768, 768),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(768, embed_dim)
        )

    def forward(self, x):
        # x shape: (Batch, Sequence Length) e.g., 16kHz audio raw waveform
        outputs = self.backbone(x)
        
        # Last hidden state shape: (B, T, 768)
        hidden_states = outputs.last_hidden_state
        
        # Mean pooling over time dimension
        pooled = torch.mean(hidden_states, dim=1)
        
        embeddings = self.projector(pooled)
        return embeddings

if __name__ == "__main__":
    model = AudioModel()
    # Dummy 1-second audio at 16kHz
    dummy_input = torch.randn(2, 16000)
    out = model(dummy_input)
    print("Audio model output shape:", out.shape)
