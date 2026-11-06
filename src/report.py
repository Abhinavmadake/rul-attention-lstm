import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import SUBSETS

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics"
MODEL_ORDER = ["lstm_last", "lstm_flatten", "lstm_attention", "lstm_fusion", "lstm_attention_fusion", "cnn_lstm"]
ABLATION_PAIRS = [
    ("lstm_attention", "lstm_last", "attention + all time steps vs last step"),
    ("lstm_flatten", "lstm_last", "all time steps, no attention, vs last step"),
    ("lstm_attention", "lstm_flatten", "attention alone, capacity matched"),
    ("lstm_fusion", "lstm_last", "fusion alone"),
    ("lstm_attention_fusion", "lstm_attention", "fusion on top of attention"),
    ("lstm_attention_fusion", "lstm_last", "full model vs plain LSTM"),
]


def collect_runs(tag):
    rows = []
    for path in sorted((ROOT / "results" / "runs" / tag).glob("*/*/seed*/metrics.json")):
        item = json.loads(path.read_text())
        row = {key: item[key] for key in ("subset", "model", "seed", "parameters", "best_val_rmse", "best_epoch", "epochs_run", "train_seconds", "cap")}
        for label_type in ("uncapped", "capped"):
            for metric, value in item["test"][label_type].items():
                row[f"{metric}_{label_type}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std(values, digits):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def ordered_models(frame):
    return [name for name in MODEL_ORDER if name in set(frame.model)]


def results_table(runs, label_type):
    rows = []
    for model in ordered_models(runs):
        row = {"model": model}
        for subset in SUBSETS:
            part = runs[(runs.model == model) & (runs.subset == subset)]
            if part.empty:
                continue
            row[f"{subset} RMSE"] = mean_std(part[f"rmse_{label_type}"], 2)
            row[f"{subset} Score"] = mean_std(part[f"score_{label_type}"], 1)
            row[f"{subset} MAE"] = mean_std(part[f"mae_{label_type}"], 2)
        rows.append(row)
    return pd.DataFrame(rows)


def parameter_table(runs):
    grouped = runs.groupby("model").agg(parameters=("parameters", "first"))
    summary = runs.groupby(["model", "subset"]).agg(best_epoch=("best_epoch", "mean"), seconds=("train_seconds", "mean"), n_seeds=("seed", "count")).reset_index()
    table = summary.pivot(index="model", columns="subset", values="n_seeds")
    table.columns = [f"{name} seeds" for name in table.columns]
    table.insert(0, "parameters", grouped["parameters"])
    return table.reindex(ordered_models(runs)).reset_index()


def ablation_table(runs, label_type):
    rows = []
    for subset in SUBSETS:
        for candidate, baseline, meaning in ABLATION_PAIRS:
            first = runs[(runs.subset == subset) & (runs.model == candidate)].set_index("seed")
            second = runs[(runs.subset == subset) & (runs.model == baseline)].set_index("seed")
            seeds = first.index.intersection(second.index)
            if len(seeds) == 0:
                continue
            rmse_delta = first.loc[seeds, f"rmse_{label_type}"] - second.loc[seeds, f"rmse_{label_type}"]
            score_delta = first.loc[seeds, f"score_{label_type}"] - second.loc[seeds, f"score_{label_type}"]
            rows.append(
                {
                    "subset": subset,
                    "comparison": f"{candidate} minus {baseline}",
                    "meaning": meaning,
                    "RMSE change": mean_std(rmse_delta, 2),
                    "seeds better (RMSE)": f"{int((rmse_delta < 0).sum())}/{len(seeds)}",
                    "Score change": mean_std(score_delta, 1),
                    "seeds better (Score)": f"{int((score_delta < 0).sum())}/{len(seeds)}",
                }
            )
    return pd.DataFrame(rows)


def ablation_means(runs, label_type):
    keep = runs[runs.model.isin(["lstm_last", "lstm_attention", "lstm_attention_fusion"])]
    return results_table(keep, label_type)


def paper_table(runs):
    paper = yaml.safe_load((ROOT / "configs" / "paper_results.yaml").read_text())
    rows = []
    for subset, models in paper.items():
        for model, reported in models.items():
            part = runs[(runs.subset == subset) & (runs.model == model)]
            if part.empty:
                continue
            rows.append(
                {
                    "subset": subset,
                    "model": model,
                    "paper RMSE": reported["rmse"],
                    "this work RMSE, capped labels": mean_std(part.rmse_capped, 2),
                    "gap (capped)": round(part.rmse_capped.mean() - reported["rmse"], 2),
                    "this work RMSE, official labels": mean_std(part.rmse_uncapped, 2),
                    "gap (official)": round(part.rmse_uncapped.mean() - reported["rmse"], 2),
                    "paper Score": reported["score"],
                    "this work Score, capped labels": mean_std(part.score_capped, 1),
                    "this work Score, official labels": mean_std(part.score_uncapped, 1),
                    "source": reported["source"],
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sort_values("subset", kind="stable").reset_index(drop=True) if len(frame) else frame


def sensitivity_table(main_runs):
    rows = []
    described = yaml.safe_load((ROOT / "configs" / "sensitivity.yaml").read_text())
    for tag, description in described.items():
        runs = collect_runs(tag)
        if runs.empty:
            continue
        for (subset, model), part in runs.groupby(["subset", "model"]):
            base = main_runs[(main_runs.subset == subset) & (main_runs.model == model)]
            rows.append(
                {
                    "variant": tag,
                    "description": description,
                    "subset": subset,
                    "model": model,
                    "cap": part.cap.iloc[0],
                    "RMSE official": mean_std(part.rmse_uncapped, 2),
                    "Score official": mean_std(part.score_uncapped, 1),
                    "RMSE capped": mean_std(part.rmse_capped, 2),
                    "Score capped": mean_std(part.score_capped, 1),
                    "main RMSE official": mean_std(base.rmse_uncapped, 2) if len(base) else "",
                    "main RMSE capped": mean_std(base.rmse_capped, 2) if len(base) else "",
                }
            )
    return pd.DataFrame(rows)


def collapsed_runs(runs, tag, threshold=1.0):
    rows = []
    for item in runs.itertuples():
        path = ROOT / "results" / "runs" / tag / item.subset / item.model / f"seed{item.seed}" / "predictions.csv"
        spread = pd.read_csv(path).predicted_rul.std()
        if spread < threshold:
            peers = runs[(runs.subset == item.subset) & (runs.model == item.model)]
            others = peers[peers.seed != item.seed]
            rows.append(
                {
                    "subset": item.subset,
                    "model": item.model,
                    "seed": item.seed,
                    "prediction std": round(spread, 4),
                    "val RMSE": round(item.best_val_rmse, 2),
                    "test RMSE official": round(item.rmse_uncapped, 2),
                    "all seeds RMSE official": mean_std(peers.rmse_uncapped, 2),
                    "other seeds RMSE official": mean_std(others.rmse_uncapped, 2),
                    "other seeds Score official": mean_std(others.score_uncapped, 1),
                    "other seeds RMSE capped": mean_std(others.rmse_capped, 2),
                }
            )
    return pd.DataFrame(rows)


def cap_error_share(runs, tag):
    rows = []
    for subset in sorted(set(runs.subset)):
        cap = runs[runs.subset == subset].cap.iloc[0]
        seeds = runs[(runs.subset == subset) & (runs.model == "lstm_attention_fusion")].seed
        frames = [pd.read_csv(ROOT / "results" / "runs" / tag / subset / "lstm_attention_fusion" / f"seed{seed}" / "predictions.csv") for seed in seeds]
        frame = pd.concat(frames)
        squared = (frame.predicted_rul - frame.true_rul) ** 2
        above = frame.true_rul > cap
        rows.append(
            {
                "subset": subset,
                "cap": cap,
                "highest true RUL": frame.true_rul.max(),
                "engines above cap": f"{above.mean():.1%}",
                "share of squared error from those engines": f"{squared[above].sum() / squared.sum():.1%}",
            }
        )
    return pd.DataFrame(rows)


def save_table(frame, name):
    frame.to_csv(METRICS / f"{name}.csv", index=False)
    text = frame.to_markdown(index=False) if len(frame) else "No runs yet."
    (METRICS / f"{name}.md").write_text(text + "\n")
    return text


def inject_tables(paths, tables):
    pattern = re.compile(r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)", re.S)
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text()
        filled = pattern.sub(lambda match: match.group(1) + tables.get(match.group(2), "Missing table.") + "\n" + match.group(3), text)
        path.write_text(filled)


def main():
    parser = argparse.ArgumentParser(description="Build every table from saved run files")
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()
    METRICS.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(args.tag)
    runs.to_csv(METRICS / "all_runs.csv", index=False)
    tables = {
        "results_official": save_table(results_table(runs, "uncapped"), "results_official_labels"),
        "results_capped": save_table(results_table(runs, "capped"), "results_capped_labels"),
        "ablation_official": save_table(ablation_means(runs, "uncapped"), "ablation_official_labels"),
        "ablation_capped": save_table(ablation_means(runs, "capped"), "ablation_capped_labels"),
        "deltas_official": save_table(ablation_table(runs, "uncapped"), "ablation_deltas_official_labels"),
        "deltas_capped": save_table(ablation_table(runs, "capped"), "ablation_deltas_capped_labels"),
        "paper": save_table(paper_table(runs), "paper_comparison"),
        "parameters": save_table(parameter_table(runs), "parameters"),
        "sensitivity": save_table(sensitivity_table(runs), "sensitivity"),
        "collapsed": save_table(collapsed_runs(runs, args.tag), "collapsed_runs"),
        "cap_share": save_table(cap_error_share(runs, args.tag), "cap_error_share"),
    }
    inject_tables([ROOT / "README.md", ROOT / "docs" / "report.md"], tables)
    print(f"{len(runs)} runs summarised in {METRICS}")


if __name__ == "__main__":
    main()
