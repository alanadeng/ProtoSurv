import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utilities.config import load_config, ensure_output_dirs


def load_existing_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return None


def plot_comparison_heatmap(comp, metric, out):
    pivot = comp.pivot_table(
        index="model",
        columns="horizon_days",
        values=metric,
        aggfunc="mean",
    )

    pivot.to_csv(
        out / f"tables/comparison_{metric}.csv"
    )

    order = (
        pivot
        .mean(axis=1)
        .sort_values(ascending=(metric == "brier"))
        .index
    )

    mat = pivot.loc[order]

    plt.figure(
        figsize=(10, max(5, 0.35 * len(mat)))
    )

    im = plt.imshow(
        mat.to_numpy(),
        aspect="auto",
    )

    plt.colorbar(
        im,
        label=metric,
    )

    plt.yticks(
        np.arange(len(mat.index)),
        mat.index.to_numpy(),
    )

    plt.xticks(
        np.arange(len(mat.columns)),
        mat.columns.to_numpy(),
    )

    plt.xlabel("Prediction horizon, days")
    plt.ylabel("Model")
    plt.title(f"Model comparison: {metric}")

    plt.tight_layout()
    plt.savefig(
        out / f"figures/comparison_heatmap_{metric}.png",
        dpi=200,
    )
    plt.close()


def main():
    cfg = load_config()

    seed = int(
        os.environ.get(
            "SEED",
            cfg["data"]["random_state"],
        )
    )

    output_dir = os.environ.get(
        "OUTPUT_DIR",
        cfg["paths"]["output_dir"],
    )

    cfg["data"]["random_state"] = seed

    out = ensure_output_dirs(output_dir)

    dfs = []

    proto = load_existing_csv(
        out / "tables/protosurv_test_metrics.csv"
    )

    baselines = load_existing_csv(
        out / "tables/published_baseline_metrics_all.csv"
    )

    if proto is not None:
        if "model" not in proto.columns:
            proto["model"] = "ProtoSurvT2D"
        dfs.append(proto)

    if baselines is not None:
        dfs.append(baselines)

    if not dfs:
        raise FileNotFoundError(
            "No model metric files found. Expected at least one of:\\n"
            f"{out / 'tables/protosurv_test_metrics.csv'}\\n"
            f"{out / 'tables/published_baseline_metrics_all.csv'}"
        )

    comp = pd.concat(
        dfs,
        ignore_index=True,
    )

    comp["seed"] = seed

    comp.to_csv(
        out / "tables/model_comparison_long.csv",
        index=False,
    )

    metrics = [
        "auroc",
        "auprc",
        "brier",
        "c_index_using_this_horizon_risk",
        "calibration_slope",
    ]

    for metric in metrics:
        if metric in comp.columns:
            plot_comparison_heatmap(
                comp,
                metric,
                out,
            )

    summary_metrics = [
        "auroc",
        "auprc",
        "brier",
        "c_index_using_this_horizon_risk",
    ]

    summary = (
        comp
        .groupby("model")[summary_metrics]
        .mean()
        .sort_values(
            ["auprc", "auroc"],
            ascending=False,
        )
    )

    summary.to_csv(
        out / "tables/model_comparison_mean_across_horizons.csv"
    )

    # Merge fit times for ProtoSurv and baselines only.
    fit_time_files = [
        out / "tables/protosurv_fit_time.csv",
        out / "tables/baseline_fit_times.csv",
    ]

    fit_times = []

    for p in fit_time_files:
        if p.exists():
            temp = pd.read_csv(p)
            temp["seed"] = seed
            fit_times.append(temp)

    if fit_times:
        fit_time_df = pd.concat(
            fit_times,
            ignore_index=True,
        )

        fit_time_df.to_csv(
            out / "tables/model_fit_times_all.csv",
            index=False,
        )

        print("\nModel fit times:")
        print(fit_time_df)

    print("\nModel comparison summary:")
    print(summary)


if __name__ == "__main__":
    main()