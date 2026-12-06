from backend.core.xai.gradcam_engine import generate_gradcam
from backend.core.xai.shap_engine import generate_audio_shap

class DecoupledXAI:
    """
    TruthLens AI implements a decoupled explainability architecture that
    independently analyzes visual and acoustic evidence.
    """
    def __init__(self):
        pass

    def explain_visual(self, image_np):
        """
        The visual branch utilizes Grad-CAM to localize manipulated facial regions.
        """
        return generate_gradcam(image_np)

    def explain_audio(self, audio_np):
        """
        The audio branch employs SHAP-based attribution analysis to identify 
        suspicious speech characteristics.
        """
        return generate_audio_shap(audio_np)
        
    def explain_multimodal(self, image_np, audio_np):
        """
        By separating the explanation generation process for each modality, 
        the framework provides interpretable forensic evidence rather than a 
        single blended explanation map.
        """
        return {
            "visual_explanation": self.explain_visual(image_np),
            "audio_explanation": self.explain_audio(audio_np)
        }
