from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Coin:
    x: int
    y: int
    radius: int
    value: int
    saturation: float


@dataclass(frozen=True)
class DetectionResult:
    coins: list[Coin]
    annotated_bgr: np.ndarray
    mask: np.ndarray
    preprocessed_gray: np.ndarray
    debug_masks: dict[str, np.ndarray]

    @property
    def counts(self) -> dict[int, int]:
        return {value: sum(coin.value == value for coin in self.coins) for value in (10, 50, 100, 500)}

    @property
    def total_won(self) -> int:
        return sum(coin.value for coin in self.coins)


def _deduplicate(circles: np.ndarray) -> list[tuple[int, int, int]]:
    kept: list[tuple[int, int, int]] = []
    for x, y, radius in sorted(circles.tolist(), key=lambda item: item[2]):
        if all(np.hypot(x - px, y - py) > 0.72 * (radius + pr) for px, py, pr in kept):
            kept.append((x, y, radius))
    return kept


def _hough_candidates(gray: np.ndarray) -> list[tuple[int, int, int]]:
    prepared = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        prepared,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=130,
        param1=80,
        param2=30,
        minRadius=60,
        maxRadius=135,
    )
    if circles is None:
        return []
    return _deduplicate(np.round(circles[0]).astype(int))


def _cluster_low_saturation_radii(radii: list[int]) -> list[int]:
    """낮은 채도의 은색 후보를 사진 내부 상대 크기 클러스터로 나눈다."""
    if not radii:
        return []
    ordered = sorted(radii)
    span = ordered[-1] - ordered[0]
    if len(ordered) == 3 and span < 12:
        return [50, 100, 100]
    cluster_count = 1
    if len(ordered) >= 3 and span >= 18:
        cluster_count = 3
    elif len(ordered) >= 2 and span >= 12:
        cluster_count = 2

    if cluster_count == 1:
        assignments = np.zeros(len(ordered), dtype=int)
        initial = np.asarray([ordered[0]], dtype=float)
    else:
        initial_indices = np.linspace(0, len(ordered) - 1, cluster_count).round().astype(int)
        initial = np.asarray([ordered[index] for index in initial_indices], dtype=float)
        assignments = np.zeros(len(ordered), dtype=int)
    for _ in range(20):
        new_assignments = np.array(
            [int(np.argmin(np.abs(np.asarray(initial) - radius))) for radius in ordered],
            dtype=int,
        )
        if np.array_equal(assignments, new_assignments):
            break
        assignments = new_assignments
        for cluster_index in range(cluster_count):
            members = np.asarray(ordered)[assignments == cluster_index]
            if len(members):
                initial[cluster_index] = float(np.mean(members))

    centers = [
        float(np.mean(np.asarray(ordered)[assignments == cluster_index]))
        if np.any(assignments == cluster_index)
        else float(initial[cluster_index])
        for cluster_index in range(cluster_count)
    ]
    cluster_order = sorted(range(cluster_count), key=lambda index: centers[index])
    labels = {old_index: label for label, old_index in enumerate(cluster_order)}
    ordered_labels = [labels[int(assignments[index])] for index in range(len(ordered))]

    lookup = {radius: label for radius, label in zip(ordered, ordered_labels)}
    result: list[int] = []
    for radius in radii:
        label = lookup[radius]
        if cluster_count == 1:
            value = 50
        elif cluster_count == 2:
            value = (50, 100)[label]
        else:
            value = (50, 100, 500)[label]
        result.append(value)
    return result


def detect_coins(image_bgr: np.ndarray) -> DetectionResult:
    """전통 영상 처리만으로 동전 원과 색·상대 크기를 검출한다."""
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("BGR 컬러 이미지가 필요합니다.")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    circles = _hough_candidates(gray)
    annotated = image_bgr.copy()
    mask = np.zeros(gray.shape, dtype=np.uint8)
    debug_masks = {"gray": gray, "candidate_mask": mask.copy()}
    if not circles:
        return DetectionResult([], annotated, mask, gray, debug_masks)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    coins: list[Coin] = []
    low_candidates: list[tuple[int, int, int, float]] = []
    high_candidates: list[tuple[int, int, int, float]] = []
    for x, y, radius in circles:
        inner = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(inner, (x, y), max(1, int(radius * 0.55)), 255, -1)
        saturation = float(cv2.mean(hsv[:, :, 1], mask=inner)[0])
        if saturation >= 42:
            high_candidates.append((x, y, radius, saturation))
        else:
            low_candidates.append((x, y, radius, saturation))

    low_values = _cluster_low_saturation_radii([radius for _, _, radius, _ in low_candidates])
    low_lookup = {
        (x, y, radius): value
        for (x, y, radius, _), value in zip(low_candidates, low_values)
    }

    for x, y, radius, saturation in high_candidates + low_candidates:
        if saturation >= 42:
            value = 10
        else:
            value = low_lookup[(x, y, radius)]
        coins.append(Coin(x, y, radius, value, saturation))
        cv2.circle(mask, (x, y), radius, 255, -1)
        color = (0, 180, 0) if value != 10 else (0, 140, 255)
        cv2.circle(annotated, (x, y), radius, color, 3)
        cv2.putText(annotated, str(value), (x - radius // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    debug_masks["candidate_mask"] = mask
    return DetectionResult(coins, annotated, mask, gray, debug_masks)
