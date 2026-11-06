import numpy as np


def phm_score(predicted, true):
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    early = np.exp(-errors[errors < 0] / 13.0) - 1.0
    late = np.exp(errors[errors >= 0] / 10.0) - 1.0
    return float(early.sum() + late.sum())


def rmse(predicted, true):
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.sqrt(np.mean(errors**2)))


def mae(predicted, true):
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.mean(np.abs(errors)))


def all_metrics(predicted, true):
    return {
        "rmse": rmse(predicted, true),
        "score": phm_score(predicted, true),
        "mae": mae(predicted, true),
    }


def evaluate_predictions(predicted, true, cap):
    """Primary metrics use the official labels. The capped set mirrors the authors' code."""
    return {
        "uncapped": all_metrics(predicted, true),
        "capped": all_metrics(predicted, np.minimum(true, cap)),
    }
