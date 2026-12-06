import torch

class TruthLensFDI:
    def __init__(self):
        """
        TruthLens Forensic Discrepancy Index (TFDI)
        This module calculates modality-specific risk indicators and an overall prediction.
        """
        pass

    def calculate_risk(self, face_logits, audio_logits, sync_logits):
        """
        Converts logits into risk percentages and combines them into an index.
        
        Args:
            face_logits (torch.Tensor): Output from the global face model branch.
            audio_logits (torch.Tensor): Output from the audio model branch.
            sync_logits (torch.Tensor): Output from the cross-attention fusion branch.
            
        Returns:
            dict: The TFDI report containing risk scores and final prediction.
        """
        
        # Convert logits to probabilities using sigmoid
        p_spatial = torch.sigmoid(face_logits).item()
        p_acoustic = torch.sigmoid(audio_logits).item()
        p_sync = torch.sigmoid(sync_logits).item()
        
        # Risk percentages (0 to 100)
        r_spatial = round(p_spatial * 100, 2)
        r_acoustic = round(p_acoustic * 100, 2)
        r_sync = round(p_sync * 100, 2)
        
        # Final Risk can be a weighted ensemble of the three components
        # Sync drift is a strong indicator of deepfakes, so we weight it highly
        final_risk_score = (0.3 * p_spatial) + (0.3 * p_acoustic) + (0.4 * p_sync)
        final_confidence = round(final_risk_score * 100, 2)
        
        # Final decision
        prediction = "FAKE" if final_confidence > 50.0 else "REAL"
        
        # Adjust confidence for REAL to be out of 100%
        if prediction == "REAL":
            final_confidence = round(100 - final_confidence, 2)

        return {
            "spatial_risk": f"{r_spatial}%",
            "acoustic_risk": f"{r_acoustic}%",
            "sync_drift_risk": f"{r_sync}%",
            "prediction": prediction,
            "confidence": f"{final_confidence}%"
        }

if __name__ == "__main__":
    tfdi = TruthLensFDI()
    
    # Dummy test (Tensors with batch size 1)
    f_logits = torch.tensor([-2.0]) # Very likely real
    a_logits = torch.tensor([1.8])  # Likely fake (voice clone)
    s_logits = torch.tensor([2.4])  # Very likely fake (lip sync fails)
    
    report = tfdi.calculate_risk(f_logits, a_logits, s_logits)
    print("TruthLens Forensic Discrepancy Index (TFDI) Report:")
    for key, val in report.items():
        print(f"{key.replace('_', ' ').title()}: {val}")
