import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import (
    Normalizer,
    add_train_rul,
    last_windows,
    left_pad_window,
    load_cmapss_file,
    sliding_windows,
    split_units,
)
from src.evaluate import mae, phm_score, rmse, evaluate_predictions
from src.features import window_features
from src.models import MODEL_NAMES, TimeFeatureAttention, build_model

MODEL_CFG = {"hidden": 8, "fc_sizes": [6, 4], "hand_hidden": 3, "cnn_channels": 5, "dropout": 0.0}


def toy_frame(lengths):
    rows = []
    for unit, length in lengths.items():
        for cycle in range(1, length + 1):
            rows.append({"unit": unit, "cycle": cycle, "a": unit * 1000.0 + cycle, "b": float(cycle)})
    return pd.DataFrame(rows)


def test_rul_labels_and_cap():
    frame = add_train_rul(toy_frame({1: 5, 2: 3}), cap=3)
    assert frame[frame.unit == 1].rul.tolist() == [3, 3, 2, 1, 0]
    assert frame[frame.unit == 2].rul.tolist() == [2, 1, 0]


def test_parser_handles_trailing_whitespace(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text(" ".join(["1", "1"] + ["0.5"] * 24) + "  \n")
    frame = load_cmapss_file(path)
    assert frame.shape == (1, 26)


def test_windows_never_cross_units():
    frame = add_train_rul(toy_frame({1: 7, 2: 6, 3: 2}), cap=100)
    windows = sliding_windows(frame, ["a", "b"], window=3, stride=1)
    assert len(windows.targets) == (7 - 2) + (6 - 2)
    owners = np.floor(windows.inputs[:, :, 0] / 1000)
    assert (owners == owners[:, :1]).all()
    assert (owners[:, 0] == windows.units).all()
    assert (np.diff(windows.inputs[:, :, 1], axis=1) == 1).all()


def test_window_label_is_rul_at_last_step():
    frame = add_train_rul(toy_frame({1: 7}), cap=100)
    windows = sliding_windows(frame, ["a", "b"], window=3, stride=1)
    assert windows.targets.tolist() == [4, 3, 2, 1, 0]
    assert windows.end_cycles.tolist() == [3, 4, 5, 6, 7]


def test_stride_is_respected():
    frame = add_train_rul(toy_frame({1: 8}), cap=100)
    assert sliding_windows(frame, ["a"], window=3, stride=2).end_cycles.tolist() == [3, 5, 7]


def test_split_units_do_not_overlap_and_are_fixed():
    train, val = split_units(np.repeat(np.arange(1, 101), 3), 0.2, seed=42)
    assert len(train) == 80 and len(val) == 20
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(1, 101))
    again_train, _ = split_units(np.arange(1, 101), 0.2, seed=42)
    assert (train == again_train).all()


def test_scaler_uses_training_rows_only():
    train = pd.DataFrame({"a": [0.0, 10.0]})
    other = pd.DataFrame({"a": [20.0, -10.0]})
    normalizer = Normalizer(["a"]).fit(train)
    assert normalizer.scalers[0].data_min_[0] == 0 and normalizer.scalers[0].data_max_[0] == 10
    assert normalizer.transform(other)["a"].tolist() == [2.0, -1.0]


def test_real_pipeline_keeps_units_apart_and_matches_paper_counts():
    from src.data import prepare
    from src.train import ROOT, load_config

    config = load_config(ROOT / "configs" / "default.yaml")
    if not (ROOT / config["data"]["raw_dir"] / "train_FD001.txt").exists():
        pytest.skip("raw data not downloaded")
    prepared = prepare("FD001", config["data"], ROOT)
    assert len(prepared.train.targets) + len(prepared.val.targets) == 17731
    assert not set(prepared.train.units) & set(prepared.val.units)
    assert prepared.train.inputs.shape[1:] == (30, 17)
    assert len(prepared.test.targets) == 100
    scaler = prepared.normalizer.scalers[0]
    frame = load_cmapss_file(ROOT / config["data"]["raw_dir"] / "train_FD001.txt")
    fit_rows = frame[frame.unit.isin(prepared.train_units)][prepared.columns]
    assert np.allclose(scaler.data_min_, fit_rows.min().to_numpy())
    assert np.allclose(scaler.data_max_, fit_rows.max().to_numpy())


def test_short_unit_is_left_padded_with_first_row():
    padded = left_pad_window(np.array([[1.0], [2.0]]), 4)
    assert padded[:, 0].tolist() == [1, 1, 1, 2]
    frame = toy_frame({1: 2, 2: 5})
    inputs, units, short = last_windows(frame, ["b"], 3)
    assert inputs.shape == (2, 3, 1) and short == [1]
    assert inputs[1, :, 0].tolist() == [3, 4, 5]


def test_phm_score_hand_calculation():
    predicted = np.array([90.0, 110.0, 100.0])
    true = np.array([103.0, 100.0, 100.0])
    expected = (math.e - 1.0) + (math.e - 1.0) + 0.0
    assert phm_score(predicted, true) == pytest.approx(expected)


def test_phm_score_penalizes_late_more():
    assert phm_score([120.0], [100.0]) > phm_score([80.0], [100.0])


def test_rmse_mae_and_capped_metrics():
    assert rmse([3.0, 3.0], [0.0, 0.0]) == 3.0
    assert mae([1.0, -1.0], [0.0, 0.0]) == 1.0
    result = evaluate_predictions(np.array([100.0]), np.array([140.0]), cap=100.0)
    assert result["capped"]["rmse"] == 0.0 and result["uncapped"]["rmse"] == 40.0


def test_handcrafted_features_match_numpy_polyfit():
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(4, 30, 3)).astype(np.float32)
    features = window_features(windows)
    assert features.shape == (4, 6)
    for row in range(4):
        for channel in range(3):
            slope = np.polyfit(np.arange(30), windows[row, :, channel], 1)[0]
            assert features[row, 2 * channel] == pytest.approx(windows[row, :, channel].mean(), abs=1e-5)
            assert features[row, 2 * channel + 1] == pytest.approx(slope, abs=1e-5)


def test_handcrafted_features_use_only_their_window():
    windows = np.zeros((2, 30, 1), dtype=np.float32)
    windows[1] = 5.0
    features = window_features(windows)
    assert features[0].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_output_shape(name):
    model = build_model(name, 17, 30, 34, MODEL_CFG)
    output = model(torch.randn(4, 30, 17), torch.randn(4, 34))
    assert output.shape == (4,)


def test_attention_weights_sum_to_one_over_time():
    attention = TimeFeatureAttention(30)
    hidden = torch.randn(4, 30, 50)
    merged, weights = attention(hidden)
    assert weights.shape == (4, 30, 50)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4, 50), atol=1e-5)
    assert not torch.allclose(weights.sum(dim=2), torch.ones(4, 30), atol=1e-3)
    assert torch.allclose(merged, hidden * weights)


def test_attention_is_exposed_only_for_attention_models():
    inputs, hand = torch.randn(2, 30, 17), torch.randn(2, 34)
    _, weights = build_model("lstm_attention_fusion", 17, 30, 34, MODEL_CFG)(inputs, hand, return_attention=True)
    assert weights.shape == (2, 30, 8)
    _, none = build_model("lstm_last", 17, 30, 34, MODEL_CFG)(inputs, hand, return_attention=True)
    assert none is None


def test_fusion_uses_hand_features_and_others_ignore_them():
    inputs = torch.randn(2, 30, 17)
    fused = build_model("lstm_fusion", 17, 30, 34, MODEL_CFG).eval()
    plain = build_model("lstm_last", 17, 30, 34, MODEL_CFG).eval()
    first, second = torch.randn(2, 34), torch.randn(2, 34)
    assert not torch.allclose(fused(inputs, first), fused(inputs, second))
    assert torch.allclose(plain(inputs, first), plain(inputs, second))


def test_near_zero_variance_rule_keeps_slow_sensors():
    from src.data import SENSOR_COLUMNS, near_zero_variance_sensors

    frame = pd.DataFrame({name: np.arange(10.0) + 2388 for name in SENSOR_COLUMNS})
    frame["sensor_1"] = 518.67
    frame["sensor_6"] = [21.60, 21.61] * 5
    assert near_zero_variance_sensors(frame) == [1, 6]


def test_table_injection_keeps_text_between_markers(tmp_path):
    from src.report import inject_tables

    path = tmp_path / "doc.md"
    path.write_text("A\n<!-- table:one -->\n<!-- /table -->\nKEEP\n<!-- table:two -->\n<!-- /table -->\nB\n")
    for value in ("x", "y"):
        inject_tables([path], {"one": f"{value}1", "two": f"{value}2"})
    assert path.read_text() == "A\n<!-- table:one -->\ny1\n<!-- /table -->\nKEEP\n<!-- table:two -->\ny2\n<!-- /table -->\nB\n"
