from pathlib import Path
import csv
import cv2
from coin_detector import detect_coins


ROOT = Path(__file__).parents[1]


def test_coin_examples_match_answers() -> None:
    with (ROOT / "sample_images/coins/answers.csv").open(encoding="utf-8-sig", newline="") as handle:
        for answer in csv.DictReader(handle):
            result = detect_coins(cv2.imread(str(ROOT / "sample_images/coins" / answer["file"])))
            assert result.counts == {10: int(answer["n_10"]), 50: int(answer["n_50"]), 100: int(answer["n_100"]), 500: int(answer["n_500"])}
            assert result.total_won == int(answer["total_won"])
