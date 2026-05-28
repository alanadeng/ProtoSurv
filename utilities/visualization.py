import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
import pandas as pd

def plot_training_history(df, out_path):
    plt.figure(figsize=(7, 5))
    plt.plot(df["epoch"].to_numpy(), df["train_loss"].to_numpy(), label="Train")
    plt.plot(df["epoch"].to_numpy(), df["val_loss"].to_numpy(), label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_metric_by_horizon(df, metric, out_path):
    plt.figure(figsize=(7, 5))
    plt.plot(df["horizon_days"].to_numpy(), df[metric].to_numpy(), marker="o")
    plt.xlabel("Prediction horizon, days")
    plt.ylabel(metric)
    plt.title(f"{metric} by prediction horizon")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_calibration(y, p, out_path, title):
    y = np.asarray(y)
    p = np.asarray(p)

    pt, pp = calibration_curve(y, p, n_bins=10, strategy="quantile")

    plt.figure(figsize=(6, 6))
    plt.plot(np.asarray(pp), np.asarray(pt), marker="o", label="Model")
    plt.plot(np.array([0, 1]), np.array([0, 1]), linestyle="--", label="Perfect calibration")
    plt.xlabel("Predicted risk")
    plt.ylabel("Observed event rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# def plot_latent_pca(z, cluster, risk, out_path):
#     z = np.asarray(z)
#     cluster = np.asarray(cluster)
#     risk = np.asarray(risk)
#
#     zz = PCA(n_components=2).fit_transform(z)
#     unique_clusters = np.unique(cluster)
#
#     # Plot 1: latent space colored by prototype cluster
#     plt.figure(figsize=(8, 6))
#
#     for k in unique_clusters:
#         idx = cluster == k
#         plt.scatter(
#             zz[idx, 0],
#             zz[idx, 1],
#             s=8,
#             alpha=0.65,
#             label=f"Cluster {k}"
#         )
#
#     plt.xlabel("Latent PC1")
#     plt.ylabel("Latent PC2")
#     plt.title(f"Prototype clusters in latent space ({len(unique_clusters)} clusters)")
#     plt.legend(
#         title="Prototype cluster",
#         markerscale=2,
#         fontsize=8,
#         title_fontsize=9,
#         loc="best"
#     )
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=200)
#     plt.close()
#
#     # Plot 2: latent space colored by predicted 5-year risk
#     plt.figure(figsize=(8, 6))
#
#     sc = plt.scatter(
#         zz[:, 0],
#         zz[:, 1],
#         c=risk,
#         s=8,
#         alpha=0.65
#     )
#
#     plt.colorbar(sc, label="Predicted 5-year MACE risk")
#     plt.xlabel("Latent PC1")
#     plt.ylabel("Latent PC2")
#     plt.title("Predicted 5-year MACE risk in latent space")
#     plt.tight_layout()
#
#     plt.savefig(
#         str(out_path).replace("latent_clusters", "latent_risk"),
#         dpi=200
#     )
#     plt.close()

def plot_latent_pca(z, cluster, risk, out_path):
    z = np.asarray(z)
    cluster = np.asarray(cluster)
    risk = np.asarray(risk)

    zz = PCA(n_components=2).fit_transform(z)

    plt.figure(figsize=(7, 6))

    for k in np.unique(cluster):
        idx = cluster == k
        plt.scatter(
            zz[idx, 0],
            zz[idx, 1],
            s=8,
            alpha=0.7,
            label=f"Prototype {k}",
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Latent patient representation by prototype")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    plt.figure(figsize=(7, 6))
    sc = plt.scatter(
        zz[:, 0],
        zz[:, 1],
        c=risk,
        s=8,
        alpha=0.7,
    )

    plt.colorbar(sc, label="Predicted risk")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Predicted risk in latent space")
    plt.tight_layout()
    plt.savefig(str(out_path).replace("latent_clusters", "latent_risk"), dpi=200)
    plt.close()

def plot_cluster_risk(cs, out_path):
    cols = [c for c in cs.columns if c.startswith("mace_rate_")]

    x = np.arange(len(cs))
    width = 0.8 / max(len(cols), 1)

    plt.figure(figsize=(9, 5))

    for i, c in enumerate(cols):
        horizon = c.replace("mace_rate_", "").replace("d", "")
        plt.bar(
            x + i * width,
            cs[c].to_numpy(),
            width=width,
            label=f"{horizon} days"
        )

    plt.xticks(
        x + width * (len(cols) - 1) / 2,
        [f"Cluster {k}" for k in cs["cluster"].to_numpy()]
    )

    plt.xlabel("Prototype cluster")
    plt.ylabel("Observed MACE rate")
    plt.title("Observed MACE rate by prototype cluster")
    plt.legend(title="Prediction horizon")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_feature_cluster_heatmap(df, feature_cols, cluster, out_path, top_n=30):
    cluster = np.asarray(cluster)

    tmp = df[feature_cols].copy()
    tmp["cluster"] = cluster

    means = tmp.groupby("cluster")[feature_cols].mean()

    selected = (
        means
        .var(axis=0)
        .sort_values(ascending=False)
        .head(top_n)
        .index
        .tolist()
    )

    mat = means[selected]
    mat_z = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-8)

    plt.figure(figsize=(12, 6))

    im = plt.imshow(mat_z.to_numpy(), aspect="auto")
    plt.colorbar(im, label="Cluster-standardized feature mean")

    plt.yticks(
        np.arange(len(mat_z.index)),
        [f"Cluster {k}" for k in mat_z.index.to_numpy()]
    )

    plt.xticks(
        np.arange(len(selected)),
        np.asarray(selected),
        rotation=90
    )

    plt.xlabel("Feature")
    plt.ylabel("Prototype cluster")
    plt.title(f"Top {len(selected)} features distinguishing prototype clusters")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_ablation_metric_bar(df, metric, out_path):

    summary = (
        df
        .groupby("model")[metric]
        .mean()
        .sort_values(
            ascending=(metric == "brier")
        )
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        summary.index.to_numpy(),
        summary.to_numpy(),
    )

    plt.xticks(
        rotation=35,
        ha="right",
    )

    plt.ylabel(metric)

    plt.title(
        f"Ablation comparison: mean {metric}"
    )

    plt.tight_layout()

    plt.savefig(
        out_path,
        dpi=200,
    )

    plt.close()


def plot_ablation_heatmap(df, metric, out_path):

    pivot = df.pivot_table(
        index="model",
        columns="horizon_days",
        values=metric,
        aggfunc="mean",
    )

    plt.figure(
        figsize=(10, max(5, 0.45 * len(pivot)))
    )

    im = plt.imshow(
        pivot.to_numpy(),
        aspect="auto",
    )

    plt.colorbar(
        im,
        label=metric,
    )

    plt.yticks(
        np.arange(len(pivot.index)),
        pivot.index.to_numpy(),
    )

    plt.xticks(
        np.arange(len(pivot.columns)),
        pivot.columns.to_numpy(),
    )

    plt.xlabel("Prediction horizon, days")

    plt.ylabel("Ablation variant")

    plt.title(
        f"Ablation heatmap: {metric}"
    )

    plt.tight_layout()

    plt.savefig(
        out_path,
        dpi=200,
    )

    plt.close()


def plot_ablation_drop(df, metric, out_path):

    full = df[
        df["model"] == "Full_ProtoSurv"
    ]

    full_map = (
        full
        .set_index("horizon_days")[metric]
        .to_dict()
    )

    rows = []

    for _, row in df.iterrows():

        if row["model"] == "Full_ProtoSurv":
            continue

        rows.append({
            "model": row["model"],
            "drop": (
                full_map[row["horizon_days"]]
                - row[metric]
            )
        })

    drop_df = pd.DataFrame(rows)

    summary = (
        drop_df
        .groupby("model")["drop"]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        summary.index.to_numpy(),
        summary.to_numpy(),
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.xticks(
        rotation=35,
        ha="right",
    )

    plt.ylabel(
        f"Performance drop in {metric}"
    )

    plt.title(
        f"Ablation performance drop: {metric}"
    )

    plt.tight_layout()

    plt.savefig(
        out_path,
        dpi=200,
    )

    plt.close()