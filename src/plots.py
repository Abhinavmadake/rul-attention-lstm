import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data import SUBSETS, add_train_rul, full_life_windows, load_cmapss_file, prepare
from src.models import build_model
from src.report import MODEL_ORDER, collect_runs
from src.train import ROOT, load_config

FIGURES = ROOT / "results" / "figures"
MODEL_COLORS = dict(zip(MODEL_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MAIN_MODEL = "lstm_attention_fusion"
SENSOR_NAMES = {2: "LPC outlet temp", 3: "HPC outlet temp", 4: "LPT outlet temp", 7: "HPC outlet pressure", 11: "HPC static pressure", 12: "Fuel flow ratio"}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 10,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 1.5,
        "legend.frameon": False,
    }
)


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name)
    plt.close(figure)


def run_path(tag, subset, model, seed):
    return ROOT / "results" / "runs" / tag / subset / model / f"seed{seed}"


def best_val_seed(runs, subset, model):
    part = runs[(runs.subset == subset) & (runs.model == model)]
    return int(part.sort_values("best_val_rmse").iloc[0].seed)


def load_checkpoint(config, prepared, tag, subset, model_name, seed):
    model = build_model(
        model_name, prepared.train.inputs.shape[2], prepared.train.inputs.shape[1], prepared.train.hand.shape[1], config["model"]
    )
    model.load_state_dict(torch.load(run_path(tag, subset, model_name, seed) / "best.pt", map_location="cpu"))
    return model.eval()


def plot_sensor_trends(config, subset="FD001"):
    frame = load_cmapss_file(ROOT / config["data"]["raw_dir"] / f"train_{subset}.txt")
    frame = add_train_rul(frame, cap=10**6)
    units = [1, 50, 100]
    figure, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for axis, (sensor, name) in zip(axes.flat, SENSOR_NAMES.items()):
        for unit, color in zip(units, [BLUE, ORANGE, AQUA]):
            rows = frame[frame.unit == unit]
            smooth = rows[f"sensor_{sensor}"].rolling(9, center=True, min_periods=1).mean()
            axis.plot(-rows.rul, rows[f"sensor_{sensor}"], color=color, alpha=0.2, linewidth=0.8)
            axis.plot(-rows.rul, smooth, color=color, label=f"Engine {unit}")
        axis.set_title(f"Sensor {sensor}: {name}")
    axes[0, 0].legend()
    for axis in axes[1]:
        axis.set_xlabel("Cycles before failure")
    figure.suptitle(f"{subset} training engines: sensors drift as failure approaches (raw values, 9-cycle mean in bold)", color=INK)
    figure.tight_layout()
    save(figure, f"sensor_trends_{subset}.png")


def plot_loss_curves(runs, tag, subset):
    models = [name for name in MODEL_ORDER if name in set(runs[runs.subset == subset].model)]
    figure, axes = plt.subplots(2, 3, figsize=(10, 5), sharey=True)
    for axis, model in zip(axes.flat, models):
        logs = [pd.read_csv(run_path(tag, subset, model, seed) / "log.csv") for seed in runs[(runs.subset == subset) & (runs.model == model)].seed]
        for column, color, label in [("train_loss", BLUE, "Train (dropout on)"), ("val_loss", ORANGE, "Validation")]:
            for log in logs:
                axis.plot(log.epoch, log[column], color=color, alpha=0.45, linewidth=1)
            axis.plot([], [], color=color, label=label)
        axis.set_yscale("log")
        axis.set_title(model)
    axes[0, 0].legend()
    for axis in axes[1]:
        axis.set_xlabel("Epoch")
    for axis in axes[:, 0]:
        axis.set_ylabel("MSE on RUL / cap")
    figure.suptitle(f"{subset}: training and validation loss, one line per seed", color=INK)
    figure.tight_layout()
    save(figure, f"loss_curves_{subset}.png")


def plot_seed_results(runs, subset):
    part = runs[runs.subset == subset]
    models = [name for name in MODEL_ORDER if name in set(part.model)]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for axis, metric, label in [(axes[0], "rmse_uncapped", "Test RMSE, official labels"), (axes[1], "score_uncapped", "Test PHM score, official labels")]:
        for row, model in enumerate(models):
            values = part[part.model == model][metric]
            axis.scatter(values, np.full(len(values), row), s=26, color=MODEL_COLORS[model], edgecolor="white", linewidth=0.8, zorder=3)
            axis.plot([values.mean()] * 2, [row - 0.3, row + 0.3], color=INK, linewidth=1.5, zorder=4)
        axis.set_xlabel(label)
        axis.set_yticks(range(len(models)), models)
        axis.invert_yaxis() if axis is axes[0] else None
    figure.suptitle(f"{subset}: each dot is one seed, the bar is the mean. Lower is better.", color=INK)
    figure.tight_layout()
    save(figure, f"seed_results_{subset}.png")


def plot_scatter(runs, tag, subset):
    seed = best_val_seed(runs, subset, MAIN_MODEL)
    frame = pd.read_csv(run_path(tag, subset, MAIN_MODEL, seed) / "predictions.csv")
    cap = runs[runs.subset == subset].cap.iloc[0]
    figure, axis = plt.subplots(figsize=(5, 4.6))
    limit = max(frame.true_rul.max(), frame.predicted_rul.max()) + 5
    axis.plot([0, limit], [0, limit], color=MUTED, linewidth=1, label="Perfect prediction")
    axis.axhline(cap, color=ORANGE, linewidth=1, linestyle="--", label=f"Training cap ({cap:.0f})")
    axis.scatter(frame.true_rul, frame.predicted_rul, s=18, color=BLUE, edgecolor="white", linewidth=0.5, label="Test engines")
    axis.set_xlabel("True RUL (official labels)")
    axis.set_ylabel("Predicted RUL")
    axis.set_title(f"{subset}: {MAIN_MODEL}, seed {seed} (lowest validation RMSE)")
    axis.legend(loc="lower right")
    save(figure, f"scatter_{subset}.png")


def plot_full_life(runs, config, tag, subset, n_engines=4):
    prepared = prepare(subset, config["data"], ROOT)
    seed = best_val_seed(runs, subset, MAIN_MODEL)
    model = load_checkpoint(config, prepared, tag, subset, MAIN_MODEL, seed)
    order = np.argsort(prepared.test.end_cycles)[::-1]
    picks = prepared.test.units[order[np.linspace(0, len(order) // 2, n_engines).astype(int)]]
    figure, axes = plt.subplots(1, n_engines, figsize=(11, 3), sharey=True)
    for axis, unit in zip(axes, picks):
        windows = full_life_windows(prepared, config["data"], int(unit), ROOT)
        with torch.no_grad():
            predicted = model(torch.from_numpy(windows.inputs), torch.from_numpy(windows.hand)).numpy() * prepared.cap
        axis.plot(windows.end_cycles, windows.targets, color=BLUE, label="True RUL")
        axis.plot(windows.end_cycles, np.minimum(windows.targets, prepared.cap), color=BLUE, linewidth=1, linestyle=":", label="True RUL, capped")
        axis.plot(windows.end_cycles, predicted, color=ORANGE, label="Predicted RUL")
        axis.set_title(f"Test engine {unit}")
        axis.set_xlabel("Cycle")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend()
    figure.suptitle(f"{subset}: predictions across each engine's observed life, seed {seed}. The longest-running half of test engines, evenly spaced.", color=INK)
    figure.tight_layout()
    save(figure, f"full_life_{subset}.png")


def plot_errors(runs, tag, subset):
    seeds = runs[(runs.subset == subset) & (runs.model == MAIN_MODEL)].seed
    frames = [pd.read_csv(run_path(tag, subset, MAIN_MODEL, seed) / "predictions.csv") for seed in seeds]
    errors = np.concatenate([(frame.predicted_rul - frame.true_rul).to_numpy() for frame in frames])
    late_share = float((errors >= 0).mean())
    figure, axis = plt.subplots(figsize=(6.5, 3.4))
    edges = np.arange(np.floor(errors.min() / 5) * 5, np.ceil(errors.max() / 5) * 5 + 5, 5)
    axis.hist(errors[errors < 0], bins=edges, color=BLUE, edgecolor="white", label=f"Early, d < 0 ({1 - late_share:.0%})")
    axis.hist(errors[errors >= 0], bins=edges, color=ORANGE, edgecolor="white", label=f"Late, d >= 0 ({late_share:.0%})")
    axis.axvline(0, color=INK, linewidth=1)
    axis.set_xlabel("d = predicted RUL - true RUL (official labels), cycles")
    axis.set_ylabel(f"Engine predictions, {len(frames)} seeds pooled")
    axis.set_title(f"{subset}: {MAIN_MODEL} error distribution")
    axis.legend()
    save(figure, f"errors_{subset}.png")
    return late_share


def plot_attention(runs, config, tag, subset):
    prepared = prepare(subset, config["data"], ROOT)
    seed = best_val_seed(runs, subset, MAIN_MODEL)
    model = load_checkpoint(config, prepared, tag, subset, MAIN_MODEL, seed)
    with torch.no_grad():
        _, weights = model(torch.from_numpy(prepared.test.inputs), torch.from_numpy(prepared.test.hand), return_attention=True)
    weights = weights.numpy()
    sample = int(np.argsort(prepared.test_true)[len(prepared.test_true) // 2])
    time_steps = weights.shape[1]
    steps = np.arange(1, time_steps + 1)
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]}, layout="constrained")
    maximum = max(weights.mean(axis=0).max(), weights[sample].max())
    for axis, values, title in [
        (axes[0], weights.mean(axis=0), "Mean over all test engines"),
        (axes[1], weights[sample], f"Test engine {prepared.test.units[sample]} (median RUL)"),
    ]:
        image = axis.imshow(values, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=maximum, extent=[0.5, values.shape[1] + 0.5, 0.5, time_steps + 0.5])
        axis.set_title(title)
        axis.set_xlabel("LSTM hidden unit")
        axis.set_ylabel("Time step (30 = newest)")
        axis.grid(False)
    figure.colorbar(image, ax=axes[1], label="Attention weight")
    mean_by_step = weights.mean(axis=(0, 2))
    axes[2].plot(steps, mean_by_step, color=BLUE, label="Mean over units and engines")
    axes[2].axhline(1 / time_steps, color=MUTED, linewidth=1, linestyle="--", label="Uniform, 1/30")
    axes[2].set_xlabel("Time step (30 = newest)")
    axes[2].set_ylabel("Attention weight")
    axes[2].set_ylim(bottom=0)
    axes[2].set_title("Mean weight per time step")
    axes[2].legend()
    save(figure, f"attention_{subset}.png")
    return {
        "subset": subset,
        "seed": seed,
        "mean_weight_last_5_steps": float(mean_by_step[-5:].mean()),
        "mean_weight_first_5_steps": float(mean_by_step[:5].mean()),
        "max_weight": float(weights.max()),
        "share_of_weight_on_last_10_steps": float(mean_by_step[-10:].sum()),
        "std_across_hidden_units_of_mean_weight": float(weights.mean(axis=0).std(axis=1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Build all figures from saved runs")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--subsets", nargs="+", default=SUBSETS)
    args = parser.parse_args()
    config = load_config(ROOT / "configs" / "default.yaml")
    runs = collect_runs(args.tag)
    plot_sensor_trends(config)
    summaries = {}
    for subset in args.subsets:
        if subset not in set(runs.subset):
            continue
        plot_loss_curves(runs, args.tag, subset)
        plot_seed_results(runs, subset)
        plot_scatter(runs, args.tag, subset)
        plot_full_life(runs, config, args.tag, subset)
        late_share = plot_errors(runs, args.tag, subset)
        summaries[subset] = {"late_share": late_share, "attention": plot_attention(runs, config, args.tag, subset)}
    (ROOT / "results" / "metrics" / "figure_summaries.json").write_text(json.dumps(summaries, indent=2))
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
