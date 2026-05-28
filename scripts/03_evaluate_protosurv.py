import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader

from utilities.config import load_config, ensure_output_dirs
from data.dataset import MultiViewSurvivalDataset
from model.protosurv import ProtoSurvT2D
from utilities.train_utils import predict
from utilities.metrics import evaluate_horizons, cluster_summary
from utilities.visualization import (
    plot_metric_by_horizon,
    plot_calibration,
    plot_latent_pca,
    plot_cluster_risk,
    plot_feature_cluster_heatmap,
)


def main():
    cfg = load_config()

    seed = int(os.environ.get("SEED", cfg["data"]["random_state"]))
    output_dir = os.environ.get("OUTPUT_DIR", cfg["paths"]["output_dir"])

    cfg["data"]["random_state"] = seed
    out = ensure_output_dirs(output_dir)

    print("\n" + "=" * 80, flush=True)
    print("Evaluating ProtoSurvT2D", flush=True)
    print(f"Seed: {seed}", flush=True)
    print(f"Output dir: {out}", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(
        out / "checkpoints/protosurv_best_model.pt",
        map_location=device,
    )

    model = ProtoSurvT2D(
        input_dims=ck["input_dims"],
        latent_dim=ck["model_cfg"]["latent_dim"],
        group_hidden_dim=ck["model_cfg"]["group_hidden_dim"],
        hidden_dim=ck["model_cfg"]["hidden_dim"],
        n_prototypes=ck["model_cfg"]["n_prototypes"],
        n_horizons=len(ck["horizons_days"]),
        dropout=ck["model_cfg"]["dropout"],
        temperature=ck["model_cfg"]["temperature"],
        n_attention_heads=ck["model_cfg"].get(
            "n_attention_heads",
            cfg["model"].get("n_attention_heads", 4),
        ),
        n_attention_layers=ck["model_cfg"].get(
            "n_attention_layers",
            cfg["model"].get("n_attention_layers", 2),
        ),
    ).to(device)

    model.load_state_dict(ck["model_state_dict"])

    te = joblib.load(out / "artifacts/test.joblib")

    ds = MultiViewSurvivalDataset(
        te["X_groups"],
        te["y"],
        te["mask"],
        te["time"],
        te["event"],
        te["ids"],
    )

    loader = DataLoader(
        ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
    )

    print("Running prediction...", flush=True)
    pred = predict(model, loader, device)

    # Save full prediction object for regenerating plots later.
    pred_path = out / "artifacts/test_predictions.joblib"
    joblib.dump(pred, pred_path)
    print(f"Saved full test predictions to: {pred_path}", flush=True)

    print("Computing metrics...", flush=True)
    met = evaluate_horizons(
        pred["time"],
        pred["event"],
        pred["risk"],
        cfg["data"]["horizons_days"],
    )

    met["model"] = "ProtoSurvT2D"
    met["seed"] = seed

    met.to_csv(
        out / "tables/protosurv_test_metrics.csv",
        index=False,
    )

    print("\nProtoSurvT2D test metrics:", flush=True)
    print(met, flush=True)

    for metric in [
        "auroc",
        "auprc",
        "brier",
        "c_index_using_this_horizon_risk",
    ]:
        plot_metric_by_horizon(
            met,
            metric,
            out / f"figures/protosurv_{metric}.png",
        )

    for j, h in enumerate(cfg["data"]["horizons_days"]):
        y = (
            (pred["event"] == 1)
            & (pred["time"] <= h)
        ).astype(int)

        known = ~(
            (pred["event"] == 0)
            & (pred["time"] < h)
        )

        if known.sum() > 0 and len(np.unique(y[known])) > 1:
            plot_calibration(
                y[known],
                pred["risk"][known, j],
                out / f"figures/protosurv_calibration_{h}d.png",
                f"ProtoSurvT2D calibration {h}d",
            )

    clusters = pred["membership"].argmax(axis=1)

    cs = cluster_summary(
        pred["membership"],
        pred["event"],
        pred["time"],
        cfg["data"]["horizons_days"],
    )

    cs.to_csv(
        out / "tables/protosurv_cluster_summary.csv",
        index=False,
    )

    plot_cluster_risk(
        cs,
        out / "figures/protosurv_cluster_mace_rates.png",
    )

    plot_latent_pca(
        pred["z"],
        clusters,
        pred["risk"][:, -1],
        out / "figures/protosurv_latent_clusters.png",
    )

    patient = pd.DataFrame(
        {
            "ID": te["ids"],
            "time": pred["time"],
            "event": pred["event"],
            "prototype_cluster": clusters,
        }
    )

    for j, h in enumerate(cfg["data"]["horizons_days"]):
        patient[f"risk_{h}d"] = pred["risk"][:, j]

    for k in range(pred["membership"].shape[1]):
        patient[f"prototype_prob_{k}"] = pred["membership"][:, k]

    patient.to_csv(
        out / "tables/protosurv_patient_predictions.csv",
        index=False,
    )

    art = joblib.load(out / "artifacts/preprocessor.joblib")
    raw = te["raw_df"].reset_index(drop=True)

    feats = [
        f
        for fs in art["selected_features"].values()
        for f in fs
        if f in raw.columns
    ]

    numeric_feats = [
        f
        for f in feats
        if pd.api.types.is_numeric_dtype(raw[f])
    ]

    heatmap_df = raw[numeric_feats].copy()
    heatmap_df = heatmap_df.replace([np.inf, -np.inf], np.nan)

    medians = heatmap_df.median(numeric_only=True)
    heatmap_df = heatmap_df.fillna(medians)

    plot_feature_cluster_heatmap(
        heatmap_df,
        numeric_feats,
        clusters,
        out / "figures/protosurv_cluster_feature_heatmap.png",
        top_n=30,
    )

    print("Evaluation finished.", flush=True)


if __name__ == "__main__":
    main()