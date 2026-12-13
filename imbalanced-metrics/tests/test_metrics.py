"""Every value metrics.py prints matches the values the video's figures were built from (data/expected_values.json)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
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


# Not in expected_values.json (the video's figures don't use them): the exact pair split behind AUROC.
PAIR_SHARES = {"pair_strict_win_share": 0.7860435386292588, "pair_tie_share": 0.0029136625501738254}


@pytest.mark.parametrize("key", sorted(PAIR_SHARES))
def test_pair_share_value(key):
    assert COMPUTED[key] == pytest.approx(PAIR_SHARES[key], abs=1e-9)


def test_auroc_is_strict_wins_plus_half_ties():
    expected = COMPUTED["pair_strict_win_share"] + 0.5 * COMPUTED["pair_tie_share"]
    assert COMPUTED["auroc"] == pytest.approx(expected, abs=1e-12)


def test_pair_shares_on_a_tiny_example():
    # Yeses 0.9 and 0.3, noes 0.7, 0.3 and 0.1. The 0.9 beats all three noes; the 0.3 beats the 0.1 and ties the 0.3.
    # 6 pairs: 4 strict wins, 1 tie.
    shares = metrics.pair_shares(np.array([0.9, 0.3]), np.array([0.7, 0.3, 0.1]))
    assert shares["pair_strict_win_share"] == pytest.approx(4 / 6)
    assert shares["pair_tie_share"] == pytest.approx(1 / 6)


def test_top_k_refuses_a_tie_at_the_cut():
    labels = np.array([1, 0, 1, 0])
    with pytest.raises(ValueError, match="tie straddles rank 2"):
        metrics.found_in_top_k(labels, np.array([0.9, 0.5, 0.5, 0.1]), 2)
    assert metrics.found_in_top_k(labels, np.array([0.9, 0.6, 0.5, 0.1]), 2) == 1
