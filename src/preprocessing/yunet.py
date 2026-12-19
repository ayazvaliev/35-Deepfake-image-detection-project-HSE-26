from __future__ import annotations

from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray


class YuNetDetector(Protocol):
    def setInputSize(self, size: tuple[int, int]) -> None: ...

    def detect(self, image: NDArray[np.uint8]) -> tuple[int, NDArray[np.float32] | None]: ...


def create_yunet(model: str | Path, detection_threshold: float = 0.9) -> YuNetDetector:
    return cast(
        YuNetDetector,
        cv2.FaceDetectorYN.create(str(model), "", (320, 320), detection_threshold, 0.3, 5000),
    )


def detect_yunet(
    image: NDArray[np.uint8],
    detector: YuNetDetector,
    detection_threshold: float = 0.9,
) -> tuple[list[list[float]], dict[str, str | int | bool]]:
    height, width = image.shape[:2]
    inputs = [("native", image)]
    if max(height, width) > 320:
        factor = 320 / max(height, width)
        resized_width = max(1, int(round(width * factor)))
        resized_height = max(1, int(round(height * factor)))
        resized = cast(
            NDArray[np.uint8],
            cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA),
        )
        inputs.append(("downscaled", resized))
    predictions = []
    counts = {"native": 0, "downscaled": 0}
    for name, detector_image in inputs:
        detector_height, detector_width = detector_image.shape[:2]
        detector.setInputSize((detector_width, detector_height))
        _, detections = detector.detect(detector_image)
        if detections is None:
            continue
        scale_x = width / detector_width
        scale_y = height / detector_height
        for detection in detections:
            row = np.asarray(detection, dtype=float).copy()
            if row.shape != (15,):
                raise ValueError("YuNet detection must have bbox, five landmarks and score")
            if not np.isfinite(row).all() or min(row[2:4]) <= 0 or row[14] < detection_threshold:
                continue
            row[[0, 2, 4, 6, 8, 10, 12]] *= scale_x
            row[[1, 3, 5, 7, 9, 11, 13]] *= scale_y
            predictions.append(row.tolist())
            counts[name] += 1
    audit: dict[str, str | int | bool] = {
        "detector_policy": "native_plus_downscaled_320",
        "detector_native_faces": counts["native"],
        "detector_downscaled_faces": counts["downscaled"],
        "detector_downscaled_applied": len(inputs) > 1,
    }
    if not predictions:
        return [], audit
    indices = cv2.dnn.NMSBoxes(
        [row[:4] for row in predictions],
        [row[14] for row in predictions],
        detection_threshold,
        0.3,
    )
    if indices is None or len(indices) == 0:
        return [], audit
    return [predictions[int(index)] for index in np.asarray(indices).reshape(-1)], audit
