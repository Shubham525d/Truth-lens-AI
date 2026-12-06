import torch
import torch.nn as nn

class MultimodalFusion(nn.Module):
    def __init__(self, face_dim=512, lip_dim=256, audio_dim=768, fused_dim=512):
        super(MultimodalFusion, self).__init__()
        
        # Project all modalities to a common dimension for attention
        self.common_dim = 256
        self.lip_proj = nn.Linear(lip_dim, self.common_dim)
        self.audio_proj = nn.Linear(audio_dim, self.common_dim)
        
        # Phoneme -> Viseme Cross-Attention
        # Audio acts as Query, Lip acts as Key & Value
        self.cross_attn = nn.MultiheadAttention(embed_dim=self.common_dim, num_heads=8, batch_first=True)
        
        # We also want to merge the global face stream
        self.face_proj = nn.Linear(face_dim, self.common_dim)
        
        # Final Fusion logic (Concat Cross-attended features with Face features)
        self.fusion_fc = nn.Sequential(
            nn.Linear(self.common_dim * 2, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, fused_dim)
        )
        
        # Dual Classification Heads
        self.classifier_binary = nn.Linear(fused_dim, 1)
        self.classifier_multi = nn.Linear(fused_dim, 5) # 5 Manipulation Types

    def forward(self, face_emb, lip_emb, audio_emb):
        # Add sequence dimension for attention (Batch, Seq_len, Dim)
        # Assuming spatial embeddings are aggregated over time, sequence length = 1
        lip_proj = self.lip_proj(lip_emb).unsqueeze(1)    # (B, 1, 256)
        audio_proj = self.audio_proj(audio_emb).unsqueeze(1) # (B, 1, 256)
        
        # Cross Attention: Audio (Query) attends to Lip (Key, Value)
        # Checking synchronization between what is heard (audio) and what is seen (lip movement)
        attn_out, _ = self.cross_attn(query=audio_proj, key=lip_proj, value=lip_proj)
        
        # Remove sequence dimension
        sync_features = attn_out.squeeze(1) # (B, 256)
        
        # Process global face stream
        face_features = self.face_proj(face_emb) # (B, 256)
        
        # Concatenate Cross-Modal Sync Features with Global Face Features
        combined = torch.cat((sync_features, face_features), dim=1) # (B, 512)
        
        fused_rep = self.fusion_fc(combined) # (B, fused_dim)
        
        logits_bin = self.classifier_binary(fused_rep) # (B, 1)
        logits_multi = self.classifier_multi(fused_rep) # (B, 5)
        
        return fused_rep, logits_bin, logits_multi

if __name__ == "__main__":
    model = MultimodalFusion()
    
    # Dummy embeddings
    f_emb = torch.randn(2, 512)
    l_emb = torch.randn(2, 256)
    a_emb = torch.randn(2, 768)
    
    fused, logits_bin, logits_multi = model(f_emb, l_emb, a_emb)
    print("Fused embedding shape:", fused.shape)
    print("Binary Logits shape:", logits_bin.shape)
    print("Multi-class Logits shape:", logits_multi.shape)
