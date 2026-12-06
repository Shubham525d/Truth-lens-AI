import cv2
import numpy as np
from pathlib import Path


def generate_heatmap(image_path):
    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (21, 21), 0)

    diff = cv2.absdiff(gray, blur)

    heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_JET)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / f"heatmap_{Path(image_path).name}"

    cv2.imwrite(str(output_path), heatmap)

    return str(output_path)