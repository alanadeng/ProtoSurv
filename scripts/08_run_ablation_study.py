import sys
import os
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from utilities.config import load_config, ensure_output_dirs
from utilities.seed import set_seed
from data.dataset import MultiViewSurvivalDataset
from utilities.metrics import evaluate_horizons
from utilities.visualization import (
    plot_latent_pca,
    plot_ablation_metric_bar,
    plot_ablation_heatmap,
    plot_ablation_drop,
)

from model.protosurv import ProtoSurvT2D
from model.ablation_models import (
    NoCrossGroupAttentionProtoSurv,
    NoFeatureAttentionProtoSurv,
    NoPrototypeSurv,
    SingleViewMLPSurv,
    masked_bce_loss,
    reconstruction_loss,
    prototype_compactness_loss,
    prototype_balance_loss,
)


def get_ablation_cfg(cfg):
    return cfg.get("ablation", {})


def ablation_value(cfg, key, default_key=None):
    ab_cfg = get_ablation_cfg(cfg)

    if key in ab_cfg:
        return ab_cfg[key]

    if default_key is not None:
        return cfg["training"][default_key]

    return cfg["training"][key]


def make_model(variant, input_dims, cfg):
    mcfg = cfg["model"]
    n_horizons = len(cfg["data"]["horizons_days"])

    common = dict(
        input_dims=input_dims,
        latent_dim=mcfg["latent_dim"],
        group_hidden_dim=mcfg["group_hidden_dim"],
        hidden_dim=mcfg["hidden_dim"],
        n_horizons=n_horizons,
        dropout=mcfg["dropout"],
    )

    n_heads = mcfg.get("n_attention_heads", 4)
    n_layers = mcfg.get("n_attention_layers", 2)

    if variant == "No_Cross_Group_Attention":
        return NoCrossGroupAttentionProtoSurv(
            **common,
            n_prototypes=mcfg["n_prototypes"],
            temperature=mcfg["temperature"],
        )

    if variant == "No_Feature_Attention":
        return NoFeatureAttentionProtoSurv(
            **common,
            n_prototypes=mcfg["n_prototypes"],
            temperature=mcfg["temperature"],
            n_attention_heads=n_heads,
            n_attention_layers=n_layers,
        )

    if variant == "No_Prototype_Layer":
        return NoPrototypeSurv(
            **common,
            n_attention_heads=n_heads,
            n_attention_layers=n_layers,
        )

    if variant == "Single_View_MLP":
        return SingleViewMLPSurv(
            input_dims=input_dims,
            latent_dim=mcfg["latent_dim"],
            hidden_dim=mcfg["hidden_dim"],
            n_horizons=n_horizons,
            dropout=mcfg["dropout"],
        )

    if variant in [
        "No_Reconstruction_Loss",
        "No_Prototype_Regularization",
    ]:
        return ProtoSurvT2D(
            input_dims=input_dims,
            latent_dim=mcfg["latent_dim"],
            group_hidden_dim=mcfg["group_hidden_dim"],
            hidden_dim=mcfg["hidden_dim"],
            n_prototypes=mcfg["n_prototypes"],
            n_horizons=n_horizons,
            dropout=mcfg["dropout"],
            temperature=mcfg["temperature"],
            n_attention_heads=n_heads,
            n_attention_layers=n_layers,
        )

    raise ValueError(f"Unknown ablation variant: {variant}")


def compute_loss(model, out, x, y, mask, cfg, variant):
    loss = cfg["training"]["survival_loss_weight"] * masked_bce_loss(
        out["logits"],
        y,
        mask,
    )

    if variant != "No_Reconstruction_Loss":
        loss = loss + cfg["training"]["reconstruction_loss_weight"] * reconstruction_loss(
            out["recon"],
            x,
        )

    has_prototypes = (
        hasattr(model, "prototype_layer")
        and out["membership"] is not None
        and out["dist"] is not None
    )

    if has_prototypes and variant != "No_Prototype_Regularization":
        loss = loss + cfg["training"]["prototype_separation_weight"] * model.prototype_layer.separation_loss()

        loss = loss + cfg["training"]["entropy_weight"] * model.prototype_layer.entropy_loss(
            out["membership"]
        )

        loss = loss + cfg["training"]["prototype_compactness_weight"] * prototype_compactness_loss(
            out["membership"],
            out["dist"],
        ).to(y.device)

    if (
            has_prototypes
            and variant != "No_Prototype_Regularization"
            and variant != "No_Prototype_Balance_Loss"
    ):
        loss = loss + cfg["training"].get(
            "prototype_balance_weight",
            0.0,
        ) * prototype_balance_loss(
            out["membership"]
        ).to(y.device)
    return loss


def run_epoch(model, loader, optimizer, device, cfg, variant, training):
    model.train(training)

    total_loss = 0.0
    n = 0

    for batch in loader:
        x = {
            g: v.to(device)
            for g, v in batch["x"].items()
        }

        y = batch["y"].to(device)
        mask = batch["mask"].to(device)

        with torch.set_grad_enabled(training):
            out = model(x)

            loss = compute_loss(
                model,
                out,
                x,
                y,
                mask,
                cfg,
                variant,
            )

            if training:
                optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    cfg["training"]["grad_clip_norm"],
                )

                optimizer.step()

        total_loss += float(loss.detach().cpu()) * y.shape[0]
        n += y.shape[0]

    return total_loss / max(n, 1)


def fit_ablation_model(model, train_ds, val_ds, device, cfg, variant):
    batch_size = ablation_value(cfg, "batch_size")
    lr = ablation_value(cfg, "lr")
    epochs = ablation_value(cfg, "epochs")
    patience = ablation_value(cfg, "early_stopping_patience")
    weight_decay = ablation_value(cfg, "weight_decay")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_state = None
    best_val_loss = np.inf
    bad_epochs = 0
    history = []

    print(
        f"Ablation training config: lr={lr}, epochs={epochs}, "
        f"batch_size={batch_size}, patience={patience}, weight_decay={weight_decay}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            cfg,
            variant,
            training=True,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            cfg,
            variant,
            training=False,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "variant": variant,
            }
        )

        print(
            f"{variant} | epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print(f"{variant}: early stopping at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, pd.DataFrame(history)


@torch.no_grad()
def predict_ablation(model, loader, device):
    model.eval()

    risks = []
    zs = []
    memberships = []
    times = []
    events = []

    for batch in loader:
        x = {
            g: v.to(device)
            for g, v in batch["x"].items()
        }

        out = model(x)

        risks.append(out["risk"].cpu().numpy())
        zs.append(out["z"].cpu().numpy())
        times.append(batch["time"].numpy())
        events.append(batch["event"].numpy())

        if out["membership"] is not None:
            memberships.append(out["membership"].cpu().numpy())

    result = {
        "risk": np.concatenate(risks),
        "z": np.concatenate(zs),
        "time": np.concatenate(times),
        "event": np.concatenate(events),
    }

    if len(memberships) > 0:
        result["membership"] = np.concatenate(memberships)
    else:
        result["membership"] = None

    return result


def load_full_model_from_checkpoint(output_dir, device, cfg):
    ckpt_path = output_dir / "checkpoints/protosurv_best_model.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Full ProtoSurv checkpoint not found: {ckpt_path}"
        )

    ck = torch.load(
        ckpt_path,
        map_location=device,
    )

    n_attention_heads = ck["model_cfg"].get(
        "n_attention_heads",
        cfg["model"].get("n_attention_heads", 4),
    )

    n_attention_layers = ck["model_cfg"].get(
        "n_attention_layers",
        cfg["model"].get("n_attention_layers", 2),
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
        n_attention_heads=n_attention_heads,
        n_attention_layers=n_attention_layers,
    ).to(device)

    model.load_state_dict(ck["model_state_dict"])

    return model


def evaluate_model(model, test_loader, device, cfg, model_name):
    pred = predict_ablation(
        model,
        test_loader,
        device,
    )

    metrics = evaluate_horizons(
        pred["time"],
        pred["event"],
        pred["risk"],
        cfg["data"]["horizons_days"],
    )

    metrics["model"] = model_name
    metrics["seed"] = cfg["data"]["random_state"]

    return metrics, pred


def save_ablation_plots(all_metrics_df, output_dir):
    metrics_to_plot = [
        "auroc",
        "auprc",
        "brier",
        "c_index_using_this_horizon_risk",
        "calibration_slope",
    ]

    for metric in metrics_to_plot:
        if metric not in all_metrics_df.columns:
            continue

        plot_ablation_metric_bar(
            all_metrics_df,
            metric,
            output_dir / f"figures/ablation_bar_{metric}.png",
        )

        plot_ablation_heatmap(
            all_metrics_df,
            metric,
            output_dir / f"figures/ablation_heatmap_{metric}.png",
        )

    for metric in [
        "auroc",
        "auprc",
        "c_index_using_this_horizon_risk",
    ]:
        if metric not in all_metrics_df.columns:
            continue

        plot_ablation_drop(
            all_metrics_df,
            metric,
            output_dir / f"figures/ablation_drop_{metric}.png",
        )


def main():
    cfg = load_config()

    seed = int(os.environ.get("SEED", cfg["data"]["random_state"]))
    output_dir = os.environ.get("OUTPUT_DIR", cfg["paths"]["output_dir"])

    cfg["data"]["random_state"] = seed
    set_seed(seed)

    output_dir = ensure_output_dirs(output_dir)

    print("\n" + "=" * 80, flush=True)
    print("Running ablation study", flush=True)
    print(f"Seed: {seed}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)
    print("=" * 80, flush=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    artifacts = joblib.load(output_dir / "artifacts/preprocessor.joblib")
    train_obj = joblib.load(output_dir / "artifacts/train.joblib")
    val_obj = joblib.load(output_dir / "artifacts/val.joblib")
    test_obj = joblib.load(output_dir / "artifacts/test.joblib")

    train_ds = MultiViewSurvivalDataset(
        train_obj["X_groups"],
        train_obj["y"],
        train_obj["mask"],
        train_obj["time"],
        train_obj["event"],
        train_obj["ids"],
    )

    val_ds = MultiViewSurvivalDataset(
        val_obj["X_groups"],
        val_obj["y"],
        val_obj["mask"],
        val_obj["time"],
        val_obj["event"],
        val_obj["ids"],
    )

    test_ds = MultiViewSurvivalDataset(
        test_obj["X_groups"],
        test_obj["y"],
        test_obj["mask"],
        test_obj["time"],
        test_obj["event"],
        test_obj["ids"],
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=ablation_value(cfg, "batch_size"),
        shuffle=False,
    )

    all_metrics = []
    all_history = []

    print("\nLoading existing Full_ProtoSurv checkpoint...", flush=True)

    full_model = load_full_model_from_checkpoint(
        output_dir,
        device,
        cfg,
    )

    full_metrics, full_pred = evaluate_model(
        full_model,
        test_loader,
        device,
        cfg,
        "Full_ProtoSurv",
    )

    all_metrics.append(full_metrics)

    if full_pred["membership"] is not None:
        full_clusters = full_pred["membership"].argmax(axis=1)

        plot_latent_pca(
            full_pred["z"],
            full_clusters,
            full_pred["risk"][:, -1],
            output_dir / "figures/ablation_latent_clusters_Full_ProtoSurv.png",
        )

    variants = [
        "No_Cross_Group_Attention",
        "No_Feature_Attention",
        "No_Prototype_Layer",
        "No_Reconstruction_Loss",
        "No_Prototype_Regularization",
        "Single_View_MLP",
        #"No_Prototype_Balance_Loss",
    ]

    for variant in variants:
        print("\n" + "-" * 80, flush=True)
        print(f"Running ablation variant: {variant}", flush=True)
        print("-" * 80, flush=True)

        model = make_model(
            variant,
            artifacts["input_dims"],
            cfg,
        ).to(device)

        model, history = fit_ablation_model(
            model,
            train_ds,
            val_ds,
            device,
            cfg,
            variant,
        )

        metrics, pred = evaluate_model(
            model,
            test_loader,
            device,
            cfg,
            variant,
        )

        all_metrics.append(metrics)
        all_history.append(history)

        metrics.to_csv(
            output_dir / f"tables/ablation_metrics_{variant}.csv",
            index=False,
        )

        history.to_csv(
            output_dir / f"tables/ablation_history_{variant}.csv",
            index=False,
        )

        print("\nAblation metrics:", flush=True)
        print(metrics, flush=True)

        if pred["membership"] is not None:
            clusters = pred["membership"].argmax(axis=1)

            plot_latent_pca(
                pred["z"],
                clusters,
                pred["risk"][:, -1],
                output_dir / f"figures/ablation_latent_clusters_{variant}.png",
            )

    all_metrics_df = pd.concat(all_metrics, ignore_index=True)

    all_metrics_df.to_csv(
        output_dir / "tables/ablation_metrics_all.csv",
        index=False,
    )

    if len(all_history) > 0:
        all_history_df = pd.concat(all_history, ignore_index=True)

        all_history_df.to_csv(
            output_dir / "tables/ablation_training_history_all.csv",
            index=False,
        )

    save_ablation_plots(all_metrics_df, output_dir)

    summary_metrics = [
        "auroc",
        "auprc",
        "brier",
        "c_index_using_this_horizon_risk",
    ]

    summary = (
        all_metrics_df
        .groupby("model")[summary_metrics]
        .mean()
        .sort_values(["auprc", "auroc"], ascending=False)
    )

    summary.to_csv(
        output_dir / "tables/ablation_summary_mean_across_horizons.csv"
    )

    print("\nAblation summary:", flush=True)
    print(summary, flush=True)

    print("\nSaved ablation outputs.", flush=True)


if __name__ == "__main__":
    main()