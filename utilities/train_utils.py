import copy
import numpy as np
import torch
from torch.utils.data import DataLoader

from model.protosurv import (
    masked_bce_loss,
    reconstruction_loss,
    prototype_compactness_loss,
)


def run_epoch(model, loader, optimizer, device, training, weights, grad_clip_norm=5.0):
    model.train(training)
    total, n = 0.0, 0

    for batch in loader:
        x = {g: v.to(device) for g, v in batch["x"].items()}
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)

        with torch.set_grad_enabled(training):
            out = model(x)

            loss = (
                weights["survival"] * masked_bce_loss(out["logits"], y, mask)
                + weights["reconstruction"] * reconstruction_loss(out["recon"], x)
            )

            if out["membership"] is not None and out["dist"] is not None:
                compact = prototype_compactness_loss(out["membership"], out["dist"])
                separation = model.prototype_layer.separation_loss()
                entropy = model.prototype_layer.entropy_loss(out["membership"])

                loss = loss + (
                    weights["prototype_separation"] * separation
                    + weights["prototype_compactness"] * compact
                    + weights["entropy"] * entropy
                )

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        total += float(loss.detach().cpu()) * y.shape[0]
        n += y.shape[0]

    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()

    risks = []
    memberships = []
    zs = []
    times = []
    events = []
    feature_attention_batches = []

    for batch in loader:
        x = {g: v.to(device) for g, v in batch["x"].items()}
        out = model(x)

        risks.append(out["risk"].cpu().numpy())
        zs.append(out["z"].cpu().numpy())
        times.append(batch["time"].numpy())
        events.append(batch["event"].numpy())

        if out["membership"] is not None:
            memberships.append(out["membership"].cpu().numpy())

        if out.get("feature_attention") is not None:
            feature_attention_batches.append({
                g: attn.cpu().numpy()
                for g, attn in out["feature_attention"].items()
            })

    result = {
        "risk": np.concatenate(risks),
        "z": np.concatenate(zs),
        "time": np.concatenate(times),
        "event": np.concatenate(events),
    }

    result["membership"] = (
        np.concatenate(memberships)
        if len(memberships) > 0
        else None
    )

    # Convert list of batch dictionaries into one dictionary:
    # feature_attention[group] = [n_patients, n_features_in_group]
    if len(feature_attention_batches) > 0:
        groups = feature_attention_batches[0].keys()
        result["feature_attention"] = {
            g: np.concatenate(
                [batch_attn[g] for batch_attn in feature_attention_batches],
                axis=0,
            )
            for g in groups
        }
    else:
        result["feature_attention"] = None

    return result


def fit_model(model, train_ds, val_ds, device, cfg):
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    weights = {
        "survival": cfg["training"]["survival_loss_weight"],
        "reconstruction": cfg["training"]["reconstruction_loss_weight"],
        "prototype_separation": cfg["training"]["prototype_separation_weight"],
        "prototype_compactness": cfg["training"]["prototype_compactness_weight"],
        "entropy": cfg["training"]["entropy_weight"],
    }

    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            True,
            weights,
            cfg["training"]["grad_clip_norm"],
        )

        val_loss = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            False,
            weights,
            cfg["training"]["grad_clip_norm"],
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= cfg["training"]["early_stopping_patience"]:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history