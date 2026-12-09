from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class DifferenceBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class DifferenceDetection:
    boxes: tuple[DifferenceBox, ...]
    warp_matrix: np.ndarray
    aligned_bgr: np.ndarray
    mask: np.ndarray
    correlation: float


def detect_differences(image_a: np.ndarray, image_b: np.ndarray) -> DifferenceDetection:
    """Align the second image to the first and find distinct changed regions."""
    if (
        image_a is None
        or image_b is None
        or image_a.ndim != 3
        or image_b.ndim != 3
        or image_a.shape[2] != 3
        or image_b.shape[2] != 3
        or image_a.dtype != np.uint8
        or image_b.dtype != np.uint8
    ):
        raise ValueError("두 그림은 8비트 BGR 컬러 이미지여야 합니다.")
    if image_a.shape != image_b.shape:
        raise ValueError("두 그림의 크기가 서로 다릅니다.")

    height, width = image_a.shape[:2]
    gray_a = cv2.GaussianBlur(cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gray_b = cv2.GaussianBlur(cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        500,
        1e-6,
    )
    try:
        correlation, warp_matrix = cv2.findTransformECC(
            gray_a,
            gray_b,
            warp_matrix,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            None,
            5,
        )
    except cv2.error as error:
        raise ValueError("두 그림을 자동 정렬하지 못했습니다.") from error

    aligned_bgr = cv2.warpAffine(
        image_b,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_area = cv2.warpAffine(
        np.full((height, width), 255, dtype=np.uint8),
        warp_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_area = cv2.erode(valid_area, np.ones((5, 5), dtype=np.uint8))

    color_difference = np.max(cv2.absdiff(image_a, aligned_bgr), axis=2).astype(
        np.uint8
    )
    color_difference = cv2.GaussianBlur(color_difference, (3, 3), 0)
    mask = np.where(
        (color_difference >= 40) & (valid_area > 0),
        255,
        0,
    ).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    mask = cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8), iterations=1)

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = tuple(
        sorted(
            (
                DifferenceBox(int(x), int(y), int(box_width), int(box_height))
                for x, y, box_width, box_height, _ in stats[1:component_count]
                if box_width >= 18 and box_height >= 18
            ),
            key=lambda box: (box.y, box.x),
        )
    )
    return DifferenceDetection(
        boxes=boxes,
        warp_matrix=warp_matrix,
        aligned_bgr=aligned_bgr,
        mask=mask,
        correlation=float(correlation),
    )


def map_point_to_reference(
    x: float,
    y: float,
    side: str,
    warp_matrix: np.ndarray,
) -> tuple[float, float]:
    """Convert a click on either image into coordinates in image A."""
    if not isfinite(x) or not isfinite(y):
        raise ValueError("클릭 좌표는 유한한 숫자여야 합니다.")
    if side == "a":
        return x, y
    if side != "b":
        raise ValueError("그림 위치는 'a' 또는 'b'여야 합니다.")
    if warp_matrix.shape != (2, 3):
        raise ValueError("정렬 변환 행렬의 크기가 올바르지 않습니다.")

    inverse = cv2.invertAffineTransform(warp_matrix)
    return (
        float(inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]),
        float(inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]),
    )


def map_reference_box(
    box: DifferenceBox,
    side: str,
    warp_matrix: np.ndarray,
) -> DifferenceBox:
    """Map a detected box in image A to the displayed image coordinates."""
    if side == "a":
        return box
    if side != "b":
        raise ValueError("그림 위치는 'a' 또는 'b'여야 합니다.")
    if warp_matrix.shape != (2, 3):
        raise ValueError("정렬 변환 행렬의 크기가 올바르지 않습니다.")

    corners = np.asarray(
        [
            [box.x, box.y, 1],
            [box.x + box.width, box.y, 1],
            [box.x, box.y + box.height, 1],
            [box.x + box.width, box.y + box.height, 1],
        ],
        dtype=np.float64,
    )
    mapped = corners @ warp_matrix.T
    min_x, min_y = np.floor(mapped.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(mapped.max(axis=0)).astype(int)
    return DifferenceBox(
        int(min_x),
        int(min_y),
        int(max_x - min_x),
        int(max_y - min_y),
    )


def find_clicked_box(
    x: float,
    y: float,
    boxes: tuple[DifferenceBox, ...],
    tolerance: int = 10,
) -> int | None:
    """Return the first difference box containing a click with the given margin."""
    if tolerance < 0:
        raise ValueError("클릭 허용 범위는 0 이상이어야 합니다.")
    for index, box in enumerate(boxes):
        if (
            box.x - tolerance <= x <= box.x + box.width + tolerance
            and box.y - tolerance <= y <= box.y + box.height + tolerance
        ):
            return index
    return None
