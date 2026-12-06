import torch
import torchvision.models as models
import os

def export_efficientnet_to_onnx(output_path="saved_models/efficientnet_b7.onnx"):
    print("Loading EfficientNet-B7 PyTorch model...")
    # Load a pretrained model for demonstration
    model = models.efficientnet_b7(pretrained=True)
    model.eval()

    # Create dummy input matching the expected input size (1 batch, 3 channels, 600x600 resolution)
    dummy_input = torch.randn(1, 3, 600, 600)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Exporting model to {output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print("Export complete!")

if __name__ == "__main__":
    export_efficientnet_to_onnx()
