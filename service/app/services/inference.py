from io import BytesIO
from typing import Protocol

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.schemas.api import FaceBox, Probability


class ImageInputError(ValueError):
    pass


class InferenceResult(BaseModel):
    probability: Probability | None
    face: FaceBox | None = None


class Predictor(Protocol):
    def predict(self, image: Image.Image) -> InferenceResult: ...


def decode_image(content: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ImageInputError("Upload a JPEG, PNG or WebP image")
            if image.width * image.height > 25_000_000:
                raise ImageInputError("The image exceeds 25 megapixels")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ImageInputError("Invalid image") from error
