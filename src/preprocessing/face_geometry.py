from __future__ import annotations

import math
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray


def square_bounds(bbox, expansion=1.3):
    x, y, width, height = map(float, bbox)
    if not all(np.isfinite([x, y, width, height])) or min(width, height) <= 0:
        raise ValueError("bbox must contain finite x, y and positive width, height")
    side = int(math.ceil(expansion * max(width, height)))
    left = int(math.floor(x + width / 2 - side / 2 + 0.5))
    top = int(math.floor(y + height / 2 - side / 2 + 0.5))
    return left, top, side, side


def square_face_crop(image, bbox, size=256, expansion=1.3):
    left, top, side, _ = square_bounds(bbox, expansion)
    height, width = image.shape[:2]
    right, bottom = left + side, top + side
    x1, y1 = max(left, 0), max(top, 0)
    x2, y2 = min(right, width), min(bottom, height)
    square = np.full((side, side, 3), 127, dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        square[y1 - top : y2 - top, x1 - left : x2 - left] = image[y1:y2, x1:x2]
    if side == size:
        crop = square
    else:
        interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
        crop = cast(NDArray[np.uint8], cv2.resize(square, (size, size), interpolation=interpolation))
    visible_area = max(0, x2 - x1) * max(0, y2 - y1)
    return crop, (left, top, side, side), 1 - visible_area / (side * side)


def crop_padding_fraction(image_shape, bounds):
    height, width = image_shape[:2]
    left, top, crop_width, crop_height = bounds
    visible_width = max(0, min(width, left + crop_width) - max(0, left))
    visible_height = max(0, min(height, top + crop_height) - max(0, top))
    return 1 - visible_width * visible_height / (crop_width * crop_height)


def adaptive_square_bounds(bbox, image_shape, expansion=1.3):
    x, y, face_width, face_height = map(float, bbox)
    if not np.isfinite([x, y, face_width, face_height, expansion]).all() or min(face_width, face_height) <= 0:
        raise ValueError("bbox and expansion must be finite with positive face dimensions")
    if not 0 < expansion <= 1.3:
        raise ValueError("adaptive expansion must be positive and at most 1.3")
    height, width = image_shape[:2]
    center_x, center_y = x + face_width / 2, y + face_height / 2
    capacity = 2 * min(center_x, center_y, width - center_x, height - center_y)
    side = int(math.floor(min(expansion * max(face_width, face_height), capacity)))
    if not 0 < center_x < width or not 0 < center_y < height or side < 1:
        raise ValueError("no centered square of at least one pixel fits inside the image")
    left = int(math.floor(center_x - side / 2 + 0.5))
    top = int(math.floor(center_y - side / 2 + 0.5))
    left = min(max(left, 0), width - side)
    top = min(max(top, 0), height - side)
    return left, top, side, side


def adaptive_face_crop(image, bbox, size=256, expansion=1.3):
    left, top, side, _ = adaptive_square_bounds(bbox, image.shape, expansion)
    square = image[top : top + side, left : left + side]
    if side == size:
        crop = square.copy()
    else:
        interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
        crop = cast(NDArray[np.uint8], cv2.resize(square, (size, size), interpolation=interpolation))
    return crop, (left, top, side, side), 0.0


def face_visibility(bbox, bounds, image_shape):
    x, y, width, height = map(float, bbox)
    left, top, side, _ = bounds
    image_height, image_width = image_shape[:2]
    visible_width = max(0.0, min(x + width, left + side, image_width) - max(x, left, 0))
    visible_height = max(0.0, min(y + height, top + side, image_height) - max(y, top, 0))
    coverage = min(1.0, max(0.0, visible_width * visible_height / (width * height)))
    return coverage, min(visible_width, visible_height)
