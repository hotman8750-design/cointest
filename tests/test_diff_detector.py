import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from coin_detector.diff_detector import (
    DifferenceBox,
    detect_differences,
    find_clicked_box,
    map_point_to_reference,
)


ROOT = Path(__file__).parents[1]
SAMPLE_DIR = ROOT / "sample_images" / "diff"


def _intersection_over_union(
    actual: DifferenceBox,
    expected: DifferenceBox,
) -> float:
    intersection_width = max(
        0,
        min(actual.x + actual.width, expected.x + expected.width)
        - max(actual.x, expected.x),
    )
    intersection_height = max(
        0,
        min(actual.y + actual.height, expected.y + expected.height)
        - max(actual.y, expected.y),
    )
    intersection = intersection_width * intersection_height
    union = (
        actual.width * actual.height
        + expected.width * expected.height
        - intersection
    )
    return intersection / union


def test_difference_examples_match_expected_count_and_regions() -> None:
    with (SAMPLE_DIR / "answers.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        answers = list(csv.DictReader(handle))

    for answer in answers:
        image_a = cv2.imread(str(SAMPLE_DIR / f"{answer['pair']}_a.png"))
        image_b = cv2.imread(str(SAMPLE_DIR / f"{answer['pair']}_b.png"))
        result = detect_differences(image_a, image_b)
        expected_boxes = [
            DifferenceBox(*map(int, values.split(",")))
            for values in answer["boxes"].split(";")
        ]

        assert len(result.boxes) == int(answer["n_diff"])
        unmatched = list(result.boxes)
        for expected in expected_boxes:
            match = next(
                (
                    actual
                    for actual in unmatched
                    if _intersection_over_union(actual, expected) >= 0.3
                    and expected.x
                    <= actual.x + actual.width / 2
                    <= expected.x + expected.width
                    and expected.y
                    <= actual.y + actual.height / 2
                    <= expected.y + expected.height
                ),
                None,
            )
            assert match is not None, f"{answer['pair']} is missing an expected region"
            unmatched.remove(match)
        assert not unmatched


def test_b_image_click_maps_back_to_reference_coordinates() -> None:
    image_a = cv2.imread(str(SAMPLE_DIR / "diff_02_a.png"))
    image_b = cv2.imread(str(SAMPLE_DIR / "diff_02_b.png"))
    result = detect_differences(image_a, image_b)
    reference_x = result.boxes[0].x + result.boxes[0].width / 2
    reference_y = result.boxes[0].y + result.boxes[0].height / 2
    matrix = result.warp_matrix
    image_b_x = matrix[0, 0] * reference_x + matrix[0, 1] * reference_y + matrix[0, 2]
    image_b_y = matrix[1, 0] * reference_x + matrix[1, 1] * reference_y + matrix[1, 2]

    mapped_x, mapped_y = map_point_to_reference(
        image_b_x,
        image_b_y,
        "b",
        result.warp_matrix,
    )

    assert mapped_x == pytest.approx(reference_x, abs=1e-4)
    assert mapped_y == pytest.approx(reference_y, abs=1e-4)


def test_click_tolerance_includes_ten_pixel_margin_only() -> None:
    box = DifferenceBox(100, 50, 20, 30)

    assert find_clicked_box(90, 40, (box,)) == 0
    assert find_clicked_box(89.9, 40, (box,)) is None


def test_difference_detector_rejects_different_image_sizes() -> None:
    image_a = np.zeros((20, 20, 3), dtype=np.uint8)
    image_b = np.zeros((21, 20, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="크기"):
        detect_differences(image_a, image_b)
