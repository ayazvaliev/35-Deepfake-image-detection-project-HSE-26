from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from src.preprocessing.face_geometry import adaptive_face_crop, face_visibility
from src.preprocessing.yunet import YuNetDetector, create_yunet, detect_yunet

from app.schemas.api import FaceBox


@dataclass(frozen=True)
class FaceCrop:
    image: NDArray[np.uint8]
    face: FaceBox
    source_bbox: tuple[float, float, float, float]
    crop_bounds: tuple[int, int, int, int]


class FaceCropper:
    def __init__(
        self,
        yunet_model: Path | None = None,
        *,
        detector: YuNetDetector | None = None,
        detector_max_side: int = 1600,
    ) -> None:
        if detector_max_side < 320:
            raise ValueError("detector_max_side must be at least 320")
        if detector is None:
            if yunet_model is None or not yunet_model.is_file():
                raise ValueError("A YuNet model file or detector is required")
            detector = create_yunet(yunet_model)
        self.detector = detector
        self.detector_max_side = detector_max_side
        self._lock = Lock()

    def crop(self, image_rgb: NDArray[np.uint8]) -> FaceCrop | None:
        if (
            image_rgb.dtype != np.uint8
            or image_rgb.ndim != 3
            or image_rgb.shape[2] != 3
            or min(image_rgb.shape[:2]) < 1
        ):
            raise ValueError("The image must be a nonempty RGB uint8 array")
        height, width = image_rgb.shape[:2]
        if min(height, width) < 32:
            return None
        image_bgr = cast(NDArray[np.uint8], cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        detector_image = image_bgr
        if max(height, width) > self.detector_max_side:
            factor = self.detector_max_side / max(height, width)
            detector_image = cast(
                NDArray[np.uint8],
                cv2.resize(
                    image_bgr,
                    (max(1, round(width * factor)), max(1, round(height * factor))),
                    interpolation=cv2.INTER_AREA,
                ),
            )
        with self._lock:
            detections, _ = detect_yunet(detector_image, self.detector)
        scale_x = width / detector_image.shape[1]
        scale_y = height / detector_image.shape[0]
        for row in detections:
            row[0] *= scale_x
            row[1] *= scale_y
            row[2] *= scale_x
            row[3] *= scale_y
        detections.sort(key=lambda row: (-row[2] * row[3], *row[:4], -row[14]))
        for row in detections:
            bbox = (row[0], row[1], row[2], row[3])
            if min(bbox[2:]) < 32:
                continue
            try:
                crop, bounds, _ = adaptive_face_crop(image_bgr, bbox, size=256, expansion=1.3)
            except ValueError:
                continue
            _, visible_min_side = face_visibility(bbox, bounds, image_bgr.shape)
            if visible_min_side < 32:
                continue
            x, y, face_width, face_height = bbox
            left, top = max(0, math.floor(x)), max(0, math.floor(y))
            right = min(width, math.ceil(x + face_width))
            bottom = min(height, math.ceil(y + face_height))
            if right <= left or bottom <= top:
                continue
            return FaceCrop(
                image=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                face=FaceBox(x=left, y=top, w=right - left, h=bottom - top),
                source_bbox=bbox,
                crop_bounds=bounds,
            )
        return None
