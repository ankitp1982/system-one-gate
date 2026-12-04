from __future__ import annotations

import pytest

from system_one_gate.calibration import CalibrationError, compute_calibration_report


def test_perfectly_calibrated_predictions_have_low_ece() -> None:
    # 80% confident predictions that hit 4 out of 5 times -> ECE == 0.0
    preds = [(0.8, True)] * 4 + [(0.8, False)]
    rep = compute_calibration_report(preds, num_bins=5)
    assert rep.ece == 0.0
    assert rep.accuracy == 0.8


def test_rejects_empty_and_out_of_range_probabilities() -> None:
    with pytest.raises(CalibrationError):
        compute_calibration_report([])
    with pytest.raises(CalibrationError):
        compute_calibration_report([(1.2, True)])
    with pytest.raises(CalibrationError):
        compute_calibration_report([(0.7, True)], num_bins=1)
