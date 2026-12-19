from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18

from app.services.inference import InferenceResult

if TYPE_CHECKING:
    from app.services.face_crop import FaceCropper

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_tensor(image: np.ndarray) -> torch.Tensor:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("The model requires a nonempty RGB uint8 image")
    interpolation = cv2.INTER_AREA if max(image.shape[:2]) > 224 else cv2.INTER_CUBIC
    view = cv2.resize(image, (224, 224), interpolation=interpolation)
    values = np.stack([view]).astype(np.float32) / 255
    values = (values - MEAN) / STD
    return torch.from_numpy(values.transpose(0, 3, 1, 2).copy())


class ResNetPredictor:
    def __init__(self, weights_path: Path, face_crop: FaceCropper, cpu_threads: int = 1):
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError("CPU inference thread count must be a positive integer")
        torch.set_num_threads(cpu_threads)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if (
            not isinstance(state, dict)
            or not state
            or not all(
                isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
            )
        ):
            raise ValueError("Expected a bare ResNet-18 state_dict checkpoint")
        if any(value.is_floating_point() and not torch.isfinite(value).all() for value in state.values()):
            raise ValueError("The model checkpoint contains nonfinite weights")
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(512, 1)
        model.load_state_dict(state, strict=True)
        self.model = model.to("cpu").eval().requires_grad_(False)
        self.face_crop = face_crop

    def predict(self, image: Image.Image, *, precropped: bool = False) -> InferenceResult:
        rgb = np.asarray(image.convert("RGB"))
        face = None
        if not precropped:
            cropped = self.face_crop.crop(rgb)
            if cropped is None:
                return InferenceResult(probability=None)
            rgb, face = cropped.image, cropped.face
        tensor = prepare_tensor(rgb)
        with torch.inference_mode():
            logits = self.model(tensor)
            if logits.numel() != 1 or not torch.isfinite(logits).all():
                raise RuntimeError("The model returned an invalid logit")
            probability = float(torch.sigmoid(logits).item())
        return InferenceResult(probability=probability, face=face)
