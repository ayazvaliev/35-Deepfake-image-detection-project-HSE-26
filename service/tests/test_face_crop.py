from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import sleep

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from src.preprocessing.face_geometry import adaptive_face_crop, adaptive_square_bounds, face_visibility
from src.preprocessing.source_crops import reconstruct_source_crop
from src.preprocessing.yunet import detect_yunet

from app.services.face_crop import FaceCropper


def detection(bbox: tuple[float, float, float, float], score: float = 0.99) -> list[float]:
    return [*bbox, *([0.0] * 10), score]


class Detector:
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.sizes: list[tuple[int, int]] = []

    def setInputSize(self, size: tuple[int, int]) -> None:
        self.sizes.append(size)

    def detect(self, image: NDArray[np.uint8]) -> tuple[int, NDArray[np.float32] | None]:
        if not self.rows or self.sizes[-1] != self.sizes[0]:
            return 0, None
        return 1, np.asarray(self.rows, dtype=np.float32)


@pytest.mark.parametrize(
    ("shape", "bbox", "bounds"),
    [
        ((480, 640), (120, 100, 100, 80), (105, 75, 130, 130)),
        ((300, 300), (-10, 30, 100, 80), (0, 30, 80, 80)),
        ((300, 300), (0, 20, 50, 100), (0, 45, 50, 50)),
        ((800, 800), (200, 200, 300, 240), (155, 125, 390, 390)),
    ],
)
def test_crop_matches_training_and_recorded_source_reconstruction(
    shape: tuple[int, int],
    bbox: tuple[float, float, float, float],
    bounds: tuple[int, int, int, int],
) -> None:
    rgb = np.random.default_rng(42).integers(0, 256, (*shape, 3), dtype=np.uint8)
    cropper = FaceCropper(detector=Detector([detection(bbox)]))
    result = cropper.crop(rgb)
    assert result is not None
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    expected, training_bounds, padding = adaptive_face_crop(bgr, bbox)
    assert result.crop_bounds == training_bounds == bounds
    assert padding == 0
    assert np.array_equal(result.image, cv2.cvtColor(expected, cv2.COLOR_BGR2RGB))
    assert np.array_equal(expected, reconstruct_source_crop(bgr, bounds, 256))
    assert result.image.shape == (256, 256, 3)
    assert result.image.dtype == np.uint8
    assert result.face.x >= 0 and result.face.y >= 0
    assert result.face.x + result.face.w <= shape[1]
    assert result.face.y + result.face.h <= shape[0]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [detection((10, 10, 31, 70))],
        [detection((-40, 10, 100, 100))],
        [detection((-90, 10, 100, 100))],
        [detection((10, 10, 80, 80), score=0.89)],
    ],
)
def test_no_usable_face_returns_none(rows: list[list[float]]) -> None:
    assert FaceCropper(detector=Detector(rows)).crop(np.zeros((200, 200, 3), dtype=np.uint8)) is None


def test_largest_face_and_coordinate_ties_are_deterministic() -> None:
    rgb = np.zeros((300, 300, 3), dtype=np.uint8)
    left = detection((10, 20, 60, 60))
    right = detection((200, 20, 60, 60))
    small = detection((100, 200, 40, 40))
    for rows in ([right, small, left], [left, right, small]):
        result = FaceCropper(detector=Detector(rows)).crop(rgb)
        assert result is not None
        assert result.source_bbox == (10, 20, 60, 60)


def test_native_small_face_and_downscaled_large_face_are_merged_in_source_coordinates() -> None:
    class ScaleDetector(Detector):
        def detect(self, image: NDArray[np.uint8]) -> tuple[int, NDArray[np.float32]]:
            rows = (
                [detection((10, 20, 32, 32))]
                if image.shape[1] == 1024
                else [[80, 80, 80, 80, 90, 100, 100, 100, 95, 110, 90, 120, 100, 120, 0.99]]
            )
            return 1, np.asarray(rows, dtype=np.float32)

    rgb = np.random.default_rng(7).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    detector = ScaleDetector([])
    rows, audit = detect_yunet(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), detector)
    assert detector.sizes == [(1024, 1024), (320, 320)]
    assert audit["detector_native_faces"] == audit["detector_downscaled_faces"] == 1
    assert sorted(row[2] for row in rows) == [32, 256]
    large = max(rows, key=lambda row: row[2])
    np.testing.assert_allclose(large[4:14], np.array([90, 100, 100, 100, 95, 110, 90, 120, 100, 120]) * 3.2)
    result = FaceCropper(detector=ScaleDetector([])).crop(rgb)
    assert result is not None
    assert result.source_bbox == (256, 256, 256, 256)
    expected, bounds, _ = adaptive_face_crop(rgb, result.source_bbox)
    assert result.crop_bounds == bounds
    assert np.array_equal(result.image, expected)


def test_service_detector_cap_is_remapped_but_crop_uses_original_pixels() -> None:
    detector = Detector([detection((100, 150, 100, 120))])
    rgb = np.random.default_rng(11).integers(0, 256, (2400, 3200, 3), dtype=np.uint8)
    result = FaceCropper(detector=detector).crop(rgb)
    assert result is not None
    assert detector.sizes == [(1600, 1200), (320, 240)]
    assert result.source_bbox == (200, 300, 200, 240)
    expected, bounds, _ = adaptive_face_crop(rgb, result.source_bbox)
    assert result.crop_bounds == bounds
    assert np.array_equal(result.image, expected)


def test_detector_mutable_input_size_is_serialized_between_requests() -> None:
    class StatefulDetector:
        def __init__(self) -> None:
            self.size: tuple[int, int] | None = None
            self.active = 0
            self.peak = 0
            self.lock = Lock()

        def setInputSize(self, size: tuple[int, int]) -> None:
            self.size = size

        def detect(self, image: NDArray[np.uint8]) -> tuple[int, NDArray[np.float32]]:
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            sleep(0.005)
            assert self.size == (image.shape[1], image.shape[0])
            with self.lock:
                self.active -= 1
            return 1, np.asarray([detection((30, 30, 50, 50))], dtype=np.float32)

    detector = StatefulDetector()
    cropper = FaceCropper(detector=detector)
    images = [np.zeros((size, size, 3), dtype=np.uint8) for size in (200, 400, 250, 600) * 3]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(cropper.crop, images))
    assert all(result is not None for result in results)
    assert detector.peak == 1


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_invalid_image_is_rejected(image: NDArray[np.uint8]) -> None:
    with pytest.raises(ValueError):
        FaceCropper(detector=Detector([])).crop(image)


def test_model_is_required_without_injected_detector(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        FaceCropper(tmp_path / "missing.onnx")
    with pytest.raises(ValueError):
        FaceCropper(detector=Detector([]), detector_max_side=128)
    assert adaptive_square_bounds((0, 20, 50, 100), (300, 300, 3)) == (0, 45, 50, 50)
    coverage, visible = face_visibility((0, 20, 50, 100), (0, 45, 50, 50), (300, 300, 3))
    assert coverage == 0.5
    assert visible == 50


@pytest.mark.parametrize("shape", [(1, 10000), (10000, 1), (31, 31), (32, 31)])
def test_image_too_narrow_for_visible_face_skips_detector(shape: tuple[int, int]) -> None:
    detector = Detector([detection((0, 0, 100, 100))])
    assert FaceCropper(detector=detector).crop(np.zeros((*shape, 3), dtype=np.uint8)) is None
    assert detector.sizes == []
