import cv2
import numpy as np
import torch

from PIL import Image

from pytorch_grad_cam import GradCAM

from pytorch_grad_cam.utils.image import (
    show_cam_on_image
)

from torchvision import transforms


def generate_gradcam(
    model,
    image_path,
    target_layer,
    output_path="outputs/heatmap.png"
):

    # =========================
    # LOAD IMAGE
    # =========================
    image = Image.open(
        image_path
    ).convert("RGB")

    # EfficientNet-B3 uses 300x300
    image = image.resize((300, 300))
    rgb_img = np.array(image) / 255.0

    # =========================
    # TRANSFORM
    # =========================
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    input_tensor = transform(
        image
    ).unsqueeze(0)

    # =========================
    # CREATE CAM
    # =========================
    cam = GradCAM(

        model=model,

        target_layers=[target_layer]
    )

    grayscale_cam = cam(

        input_tensor=input_tensor
    )[0]

    # =========================
    # OVERLAY
    # =========================
    visualization = show_cam_on_image(

        rgb_img,

        grayscale_cam,

        use_rgb=True
    )

    # =========================
    # SAVE
    # =========================
    cv2.imwrite(

        output_path,

        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    return output_path