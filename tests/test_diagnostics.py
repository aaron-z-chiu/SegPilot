import numpy as np
import pytest

from src.evaluation.diagnostics import PredictionDiagnostics


def test_diagnostic_selection_confusion_accuracy_and_empty_selection():
    confidence = np.array([[0.9,0.6,0.8,0.4]])
    prediction = np.array([[0,1,2,1]])
    target = np.array([[0,0,1,1]])
    diagnostic = PredictionDiagnostics(threshold=0.8)
    diagnostic.update(confidence, prediction, target)
    result = diagnostic.compute()
    assert result["selected_pixels"] == 2
    assert result["selected_coverage"] == result["selected_pixel_accuracy"] == result["all_pixel_accuracy"] == 0.5
    assert result["selected_confusion_matrix"] == [[1,0,0],[0,0,1],[0,0,0]]
    assert result["mean_confidence"] == pytest.approx(0.675)
    assert sum(b["count"] for b in result["confidence_bins"]) == 4
    empty = PredictionDiagnostics(threshold=1)
    empty.update(confidence, prediction, target)
    assert empty.compute()["selected_pixel_accuracy"] is None
    assert empty.compute()["selected_coverage"] == 0
