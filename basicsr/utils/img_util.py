from pathlib import Path

import cv2
import numpy as np
import torch


def read_rgb(path):
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)


def img2tensor(rgb):
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


def tensor2img(tensor):
    rgb = tensor.squeeze(0).detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (rgb[..., ::-1] * 255.0).round().astype(np.uint8)


def imwrite(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")
