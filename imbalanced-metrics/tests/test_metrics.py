"""Every value metrics.py prints matches the values the video's figures were built from (data/expected_values.json)."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import metrics  # noqa: E402

EXPECTED = json.loads((ROOT / "data" / "expected_values.json").read_text())
COMPUTED = metrics.compute()


def test_scores_file_is_the_one_the_values_came_from():
    digest = hashlib.sha256((ROOT / "data" / "rf_scores.npz").read_bytes()).hexdigest()
    assert digest == EXPECTED["scores_sha256"]


@pytest.mark.parametrize("key", sorted(EXPECTED["values"]))
def test_value_matches(key):
    assert COMPUTED[key] == pytest.approx(EXPECTED["values"][key], abs=1e-9)


def test_four_boxes_cover_every_customer():
    for tag in ("050", "018"):
        assert sum(COMPUTED[f"{k}_{tag}"] for k in ("tp", "fp", "fn", "tn")) == COMPUTED["n"]


def test_specificity_is_one_minus_fpr():
    for tag in ("050", "018"):
        assert COMPUTED[f"specificity_{tag}"] == pytest.approx(1 - COMPUTED[f"fpr_{tag}"], abs=1e-12)


def test_f1_is_harmonic_mean():
    for tag in ("050", "018"):
        p, r = COMPUTED[f"precision_{tag}"], COMPUTED[f"recall_{tag}"]
        assert COMPUTED[f"f1_{tag}"] == pytest.approx(2 * p * r / (p + r), abs=1e-12)
