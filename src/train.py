import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import SUBSETS, prepare
from src.evaluate import rmse, evaluate_predictions
from src.models import MODEL_NAMES, build_model, count_parameters

ROOT = Path(__file__).resolve().parent.parent


def select_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path, overrides=()):
    with open(path) as handle:
        config = yaml.safe_load(handle)
    for override in overrides:
        key, value = override.split("=", 1)
        node = config
        *parents, leaf = key.split(".")
        for parent in parents:
            node = node[parent]
        node[leaf] = yaml.safe_load(value)
    return config


def to_tensors(window_set, device):
    return (
        torch.from_numpy(window_set.inputs).to(device),
        torch.from_numpy(window_set.hand).to(device),
    )


def predict(model, inputs, hand, cap, batch_size=4096):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            stop = start + batch_size
            outputs.append(model(inputs[start:stop], hand[start:stop]).cpu())
    return torch.cat(outputs).numpy() * cap


def fit(model, prepared, train_cfg, device, seed, log_path=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    loss_function = torch.nn.MSELoss()
    train_inputs, train_hand = to_tensors(prepared.train, device)
    train_targets = torch.from_numpy(prepared.train.targets / prepared.cap).to(device)
    val_inputs, val_hand = to_tensors(prepared.val, device)
    shuffler = torch.Generator().manual_seed(seed)

    best_rmse, best_epoch, best_state, stale = float("inf"), 0, None, 0
    history = []
    batch_size = train_cfg["batch_size"]
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        started = time.time()
        model.train()
        order = torch.randperm(len(train_inputs), generator=shuffler).to(device)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(model(train_inputs[batch], train_hand[batch]), train_targets[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            optimizer.step()
            total_loss += loss.item() * len(batch)
        val_predictions = predict(model, val_inputs, val_hand, prepared.cap)
        val_rmse = rmse(val_predictions, prepared.val.targets)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(order),
                "val_loss": float(np.mean((val_predictions / prepared.cap - prepared.val.targets / prepared.cap) ** 2)),
                "val_rmse": val_rmse,
                "seconds": time.time() - started,
            }
        )
        if val_rmse < best_rmse:
            best_rmse, best_epoch, stale = val_rmse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= train_cfg["patience"]:
                break
    model.load_state_dict(best_state)
    if log_path is not None:
        with open(log_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return best_rmse, best_epoch, len(history)


def run_dir(tag, subset, model_name, seed):
    return ROOT / "results" / "runs" / tag / subset / model_name / f"seed{seed}"


def run_one(config, subset, model_name, seed, tag, prepared=None):
    output = run_dir(tag, subset, model_name, seed)
    output.mkdir(parents=True, exist_ok=True)
    device = select_device(config["train"]["device"])
    prepared = prepared or prepare(subset, config["data"], ROOT)
    set_seed(seed)
    model = build_model(
        model_name,
        prepared.train.inputs.shape[2],
        prepared.train.inputs.shape[1],
        prepared.train.hand.shape[1],
        config["model"],
    ).to(device)

    started = time.time()
    best_val_rmse, best_epoch, epochs_run = fit(
        model, prepared, config["train"], device, seed, output / "log.csv"
    )
    seconds = time.time() - started

    torch.save(model.state_dict(), output / "best.pt")
    test_inputs, test_hand = to_tensors(prepared.test, device)
    predictions = predict(model, test_inputs, test_hand, prepared.cap)
    pd.DataFrame(
        {"unit": prepared.test.units, "true_rul": prepared.test_true, "predicted_rul": predictions}
    ).to_csv(output / "predictions.csv", index=False)

    metrics = {
        "subset": subset,
        "model": model_name,
        "seed": seed,
        "tag": tag,
        "device": str(device),
        "parameters": count_parameters(model),
        "best_val_rmse": best_val_rmse,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "train_seconds": seconds,
        "cap": prepared.cap,
        "test": evaluate_predictions(predictions, prepared.test_true, prepared.cap),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def write_preprocessing_log(prepared, config):
    summary = {
        "subset": prepared.subset,
        "rul_cap": prepared.cap,
        "input_columns": prepared.columns,
        "sensors_dropped_per_paper": config["data"]["drop_sensors"],
        "near_zero_variance_sensors_in_train_units": prepared.near_zero_sensors,
        "train_units": len(prepared.train_units),
        "val_units": len(prepared.val_units),
        "val_unit_ids": [int(unit) for unit in prepared.val_units],
        "train_windows": len(prepared.train.targets),
        "val_windows": len(prepared.val.targets),
        "test_windows": len(prepared.test.targets),
        "padded_test_units": prepared.padded_test_units,
        "normalization": config["data"]["normalization"],
    }
    path = ROOT / "results" / "metrics" / f"preprocessing_{prepared.subset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))


def overfit_check(config, subset="FD001", steps=1500, n_samples=32):
    prepared = prepare(subset, config["data"], ROOT)
    device = torch.device("cpu")
    picks = np.linspace(0, len(prepared.train.targets) - 1, n_samples).astype(int)
    inputs = torch.from_numpy(prepared.train.inputs[picks]).to(device)
    hand = torch.from_numpy(prepared.train.hand[picks]).to(device)
    targets = torch.from_numpy(prepared.train.targets[picks] / prepared.cap).to(device)
    results = {}
    for name in MODEL_NAMES:
        set_seed(42)
        model = build_model(name, inputs.shape[2], inputs.shape[1], hand.shape[1], config["model"], dropout=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["train"]["lr"])
        model.train()
        first_loss = None
        for _ in range(steps):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(inputs, hand), targets)
            loss.backward()
            optimizer.step()
            first_loss = first_loss if first_loss is not None else loss.item()
        final_rmse = float(np.sqrt(loss.item()) * prepared.cap)
        results[name] = {
            "first_loss": first_loss,
            "final_loss": loss.item(),
            "final_rmse_cycles": final_rmse,
            "passed": final_rmse < 3.0,
        }
    path = ROOT / "results" / "metrics" / "overfit_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"subset": subset, "samples": n_samples, "steps": steps, "models": results}, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate one model on one C-MAPSS subset")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--model", choices=MODEL_NAMES, default="lstm_attention_fusion")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--tag", default="main")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], help="for example train.max_epochs=5")
    parser.add_argument("--overfit-check", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    torch.set_num_threads(config["train"]["num_threads"])
    if args.overfit_check:
        for name, outcome in overfit_check(config).items():
            print(f"{name}: final RMSE {outcome['final_rmse_cycles']:.3f} cycles, passed={outcome['passed']}")
        return

    prepared = prepare(args.subset, config["data"], ROOT)
    write_preprocessing_log(prepared, config)
    for seed in args.seeds or config["seeds"]:
        if args.skip_existing and (run_dir(args.tag, args.subset, args.model, seed) / "metrics.json").exists():
            continue
        metrics = run_one(config, args.subset, args.model, seed, args.tag, prepared)
        print(
            f"{args.subset} {args.model} seed {seed} on {metrics['device']}: "
            f"val RMSE {metrics['best_val_rmse']:.2f} (epoch {metrics['best_epoch']}/{metrics['epochs_run']}), "
            f"test RMSE {metrics['test']['uncapped']['rmse']:.2f}, score {metrics['test']['uncapped']['score']:.1f}, "
            f"{metrics['train_seconds']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
