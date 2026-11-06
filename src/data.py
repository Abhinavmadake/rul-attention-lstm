from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.features import window_features

SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def load_cmapss_file(path):
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: expected {len(COLUMNS)} columns, got {frame.shape[1]}")
    frame.columns = COLUMNS
    frame[["unit", "cycle"]] = frame[["unit", "cycle"]].astype(int)
    return frame


def load_rul_file(path):
    return pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=np.float64)


def add_train_rul(frame, cap):
    last_cycle = frame.groupby("unit")["cycle"].transform("max")
    labelled = frame.copy()
    labelled["rul"] = (last_cycle - frame["cycle"]).clip(upper=cap).astype(np.float64)
    return labelled


def split_units(units, val_fraction, seed):
    shuffled = np.random.default_rng(seed).permutation(np.unique(units))
    n_val = int(round(len(shuffled) * val_fraction))
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])


def feature_columns(drop_sensors, use_settings):
    kept = [f"sensor_{i}" for i in range(1, 22) if i not in set(drop_sensors)]
    return (SETTING_COLUMNS if use_settings else []) + kept


def near_zero_variance_sensors(frame, max_distinct_values=2):
    counts = frame[SENSOR_COLUMNS].nunique()
    return [int(name.split("_")[1]) for name in SENSOR_COLUMNS if counts[name] <= max_distinct_values]


class Normalizer:
    """Min-max scaling fit once on training rows, globally or per operating condition."""

    def __init__(self, columns, mode="global_minmax", n_conditions=1, seed=0):
        self.columns = columns
        self.mode = mode
        self.n_conditions = n_conditions
        self.seed = seed
        self.scalers = {}
        self.clusterer = None

    def _conditions(self, frame):
        if self.clusterer is None:
            return np.zeros(len(frame), dtype=int)
        return self.clusterer.predict(frame[SETTING_COLUMNS].to_numpy())

    def fit(self, frame):
        if self.mode == "per_condition_minmax" and self.n_conditions > 1:
            self.clusterer = KMeans(self.n_conditions, n_init=10, random_state=self.seed)
            self.clusterer.fit(frame[SETTING_COLUMNS].to_numpy())
        elif self.mode not in ("global_minmax", "per_condition_minmax"):
            raise ValueError(f"unknown normalization {self.mode}")
        conditions = self._conditions(frame)
        for condition in np.unique(conditions):
            rows = frame.loc[conditions == condition, self.columns]
            self.scalers[int(condition)] = MinMaxScaler().fit(rows.to_numpy())
        return self

    def transform(self, frame):
        scaled = frame.copy()
        conditions = self._conditions(frame)
        values = frame[self.columns].to_numpy(dtype=np.float64)
        output = np.empty_like(values)
        for condition in np.unique(conditions):
            mask = conditions == condition
            output[mask] = self.scalers[int(condition)].transform(values[mask])
        scaled[self.columns] = output
        return scaled


@dataclass
class WindowSet:
    inputs: np.ndarray
    hand: np.ndarray | None
    targets: np.ndarray
    units: np.ndarray
    end_cycles: np.ndarray


def sliding_windows(frame, columns, window, stride):
    inputs, targets, units, end_cycles = [], [], [], []
    for unit, rows in frame.groupby("unit", sort=True):
        rows = rows.sort_values("cycle")
        if len(rows) < window:
            continue
        values = rows[columns].to_numpy(dtype=np.float32)
        views = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
        views = views.transpose(0, 2, 1)[::stride]
        ends = np.arange(window - 1, len(rows), stride)
        inputs.append(views)
        targets.append(rows["rul"].to_numpy()[ends])
        units.append(np.full(len(ends), unit))
        end_cycles.append(rows["cycle"].to_numpy()[ends])
    return WindowSet(
        np.concatenate(inputs).astype(np.float32),
        None,
        np.concatenate(targets).astype(np.float32),
        np.concatenate(units),
        np.concatenate(end_cycles),
    )


def left_pad_window(values, window):
    """Repeat the first observed cycle in front of a unit shorter than the window."""
    missing = window - len(values)
    if missing <= 0:
        return values[-window:]
    return np.concatenate([np.repeat(values[:1], missing, axis=0), values])


def last_windows(frame, columns, window):
    inputs, units, padded = [], [], []
    for unit, rows in frame.groupby("unit", sort=True):
        values = rows.sort_values("cycle")[columns].to_numpy(dtype=np.float32)
        if len(values) < window:
            padded.append(int(unit))
        inputs.append(left_pad_window(values, window))
        units.append(unit)
    return np.stack(inputs), np.array(units), padded


@dataclass
class Prepared:
    subset: str
    cap: float
    columns: list
    train: WindowSet
    val: WindowSet
    test: WindowSet
    test_true: np.ndarray
    normalizer: Normalizer
    hand_scaler: StandardScaler
    train_units: np.ndarray
    val_units: np.ndarray
    padded_test_units: list
    near_zero_sensors: list


def prepare(subset, data_cfg, root="."):
    raw_dir = Path(root) / data_cfg["raw_dir"]
    cap = float(data_cfg["rul_cap"][subset])
    window = data_cfg["window"]
    columns = feature_columns(data_cfg["drop_sensors"], data_cfg["use_settings"])

    train_frame = add_train_rul(load_cmapss_file(raw_dir / f"train_{subset}.txt"), cap)
    test_frame = load_cmapss_file(raw_dir / f"test_{subset}.txt")
    test_true = load_rul_file(raw_dir / f"RUL_{subset}.txt")

    train_units, val_units = split_units(
        train_frame["unit"].to_numpy(), data_cfg["val_fraction"], data_cfg["split_seed"]
    )
    fit_frame = train_frame[train_frame["unit"].isin(train_units)]
    val_frame = train_frame[train_frame["unit"].isin(val_units)]

    normalizer = Normalizer(
        columns,
        data_cfg["normalization"],
        data_cfg["n_conditions"][subset],
        data_cfg["split_seed"],
    ).fit(fit_frame)

    train_set = sliding_windows(normalizer.transform(fit_frame), columns, window, data_cfg["stride"])
    val_set = sliding_windows(normalizer.transform(val_frame), columns, window, data_cfg["stride"])
    test_inputs, test_units, padded = last_windows(normalizer.transform(test_frame), columns, window)

    hand_scaler = StandardScaler().fit(window_features(train_set.inputs))

    def hand_features(inputs):
        return hand_scaler.transform(window_features(inputs)).astype(np.float32)

    train_set.hand = hand_features(train_set.inputs)
    val_set.hand = hand_features(val_set.inputs)
    test_set = WindowSet(
        test_inputs,
        hand_features(test_inputs),
        test_true.astype(np.float32),
        test_units,
        test_frame.groupby("unit")["cycle"].max().to_numpy(),
    )
    return Prepared(
        subset,
        cap,
        columns,
        train_set,
        val_set,
        test_set,
        test_true,
        normalizer,
        hand_scaler,
        train_units,
        val_units,
        padded,
        near_zero_variance_sensors(fit_frame),
    )


def full_life_windows(prepared, data_cfg, unit, root="."):
    """All windows of one test unit, with true RUL back-computed from its final value."""
    raw_dir = Path(root) / data_cfg["raw_dir"]
    frame = load_cmapss_file(raw_dir / f"test_{prepared.subset}.txt")
    rows = frame[frame["unit"] == unit].sort_values("cycle")
    final_rul = prepared.test_true[list(prepared.test.units).index(unit)]
    rows = rows.assign(rul=final_rul + rows["cycle"].max() - rows["cycle"])
    windows = sliding_windows(
        prepared.normalizer.transform(rows), prepared.columns, data_cfg["window"], 1
    )
    windows.hand = prepared.hand_scaler.transform(window_features(windows.inputs)).astype(np.float32)
    return windows
