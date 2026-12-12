import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from holdout_analysis import bootstrap_f1, moving_block_indices


def test_resampling_keeps_contiguous_blocks_and_reproducible_pairs():
    idx = moving_block_indices(9, 3, 100, 441)
    assert idx.shape == (100, 9)
    assert idx.min() >= 0 and idx.max() <= 8
    np.testing.assert_array_equal(np.diff(idx.reshape(100, 3, 3), axis=2),
                                  np.ones((100, 3, 2), dtype=int))
    np.testing.assert_array_equal(idx, moving_block_indices(9, 3, 100, 441))


def test_identical_predictions_have_exact_zero_paired_difference():
    y = np.array([0, 1, 2] * 20)
    p = np.array([0, 1, 1] * 20)
    draws = bootstrap_f1(y, {"a": p, "b": p}, 5, 100, 441)
    np.testing.assert_array_equal(draws["a"] - draws["b"], np.zeros(100))
    assert ((draws["a"] >= 0) & (draws["a"] <= 1)).all()


def test_perfect_predictions_have_f1_one_when_all_classes_present():
    y = np.array([0, 1, 2] * 20)
    draws = bootstrap_f1(y, {"perfect": y}, 6, 100, 441)
    np.testing.assert_allclose(draws["perfect"], 1.)


def test_invalid_lengths_and_blocks_are_rejected():
    with pytest.raises(ValueError): moving_block_indices(5, 6, 100, 441)
    with pytest.raises(ValueError): bootstrap_f1(np.array([0, 1]), {"bad": np.array([1])}, 1, 100, 441)
