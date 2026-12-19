from io import BytesIO
from typing import Protocol

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.schemas.api import FaceBox, Probability


class ImageInputError(ValueError):
    pass


class InferenceResult(BaseModel):
    probability: Probability | None
    face: FaceBox | None = None


class Predictor(Protocol):
    def predict(self, image: Image.Image, *, precropped: bool = False) -> InferenceResult: ...


def decode_image(content: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ImageInputError("Upload a JPEG, PNG or WebP image")
            if image.width * image.height > 25_000_000:
                raise ImageInputError("The image exceeds 25 megapixels")
        bgr = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ImageInputError("Invalid image")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, cv2.error) as error:
        raise ImageInputError("Invalid image") from error
