import sys
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from lifelines import CoxPHFitter, WeibullAFTFitter, LogNormalAFTFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

import torchtuples as tt
from pycox.models import CoxPH, DeepHitSingle
from pycox.preprocessing.label_transforms import LabTransDiscreteTime

from utilities.config import load_config, ensure_output_dirs
from utilities.seed import set_seed
from utilities.baseline_utils import get_flat_splits, save_prediction_table
from utilities.metrics import evaluate_horizons


def evaluate_and_save(name, preds, data, cfg, out):
    metrics = evaluate_horizons(
        data["time_test"],
        data["event_test"],
        preds,
        cfg["data"]["horizons_days"],
    )
    metrics["model"] = name

    metrics.to_csv(out / f"tables/metrics_{name}.csv", index=False)

    save_prediction_table(
        out / f"tables/predictions_{name}.csv",
        name,
        data["ids_test"],
        data["time_test"],
        data["event_test"],
        preds,
        cfg["data"]["horizons_days"],
    )

    return metrics


def select_top_variance_features(X_train, max_features):
    k = min(max_features, X_train.shape[1])
    return np.argsort(X_train.var(axis=0))[::-1][:k]


def make_survival_df(X, time, event, feature_idx):
    df = pd.DataFrame(
        X[:, feature_idx],
        columns=[f"x{i}" for i in feature_idx],
    )

    # lifelines AFT models require strictly positive durations
    df["time"] = np.maximum(np.asarray(time, dtype=float), 1e-3)
    df["event"] = event.astype(int)

    return df


def run_coxph(data, cfg):
    horizons = cfg["data"]["horizons_days"]
    idx = select_top_variance_features(
        data["X_train"],
        cfg["baselines"]["cox_max_features"],
    )

    train_df = make_survival_df(
        data["X_train"],
        data["time_train"],
        data["event_train"],
        idx,
    )

    test_df = pd.DataFrame(
        data["X_test"][:, idx],
        columns=[f"x{i}" for i in idx],
    )

    model = CoxPHFitter(
        penalizer=cfg["baselines"].get("cox_penalizer", 0.1)
    )

    model.fit(
        train_df,
        duration_col="time",
        event_col="event",
        show_progress=False,
    )

    surv = model.predict_survival_function(
        test_df,
        times=horizons,
    )

    preds = 1.0 - surv.T.values
    return "CoxPH", np.clip(preds, 0, 1)


def run_weibull_aft(data, cfg):
    horizons = cfg["data"]["horizons_days"]
    idx = select_top_variance_features(
        data["X_train"],
        cfg["baselines"]["aft_max_features"],
    )

    train_df = make_survival_df(
        data["X_train"],
        data["time_train"],
        data["event_train"],
        idx,
    )

    test_df = pd.DataFrame(
        data["X_test"][:, idx],
        columns=[f"x{i}" for i in idx],
    )

    model = WeibullAFTFitter(
        penalizer=cfg["baselines"].get("aft_penalizer", 0.1)
    )

    model.fit(
        train_df,
        duration_col="time",
        event_col="event",
    )

    surv = model.predict_survival_function(
        test_df,
        times=horizons,
    )

    preds = 1.0 - surv.T.values
    return "WeibullAFT", np.clip(preds, 0, 1)


def run_lognormal_aft(data, cfg):
    horizons = cfg["data"]["horizons_days"]
    idx = select_top_variance_features(
        data["X_train"],
        cfg["baselines"]["aft_max_features"],
    )

    train_df = make_survival_df(
        data["X_train"],
        data["time_train"],
        data["event_train"],
        idx,
    )

    test_df = pd.DataFrame(
        data["X_test"][:, idx],
        columns=[f"x{i}" for i in idx],
    )

    model = LogNormalAFTFitter(
        penalizer=cfg["baselines"].get("aft_penalizer", 0.1)
    )

    model.fit(
        train_df,
        duration_col="time",
        event_col="event",
    )

    surv = model.predict_survival_function(
        test_df,
        times=horizons,
    )

    preds = 1.0 - surv.T.values
    return "LogNormalAFT", np.clip(preds, 0, 1)


def run_deepsurv_pycox(data, cfg):
    net = tt.practical.MLPVanilla(
        data["X_train"].shape[1],
        cfg["baselines"]["pycox_hidden_layers"],
        1,
        batch_norm=True,
        dropout=cfg["baselines"]["pycox_dropout"],
    )

    model = CoxPH(net, tt.optim.Adam)
    model.optimizer.set_lr(cfg["training"]["lr"])

    y_train = (
        data["time_train"].astype("float32"),
        data["event_train"].astype("float32"),
    )

    y_val = (
        data["time_val"].astype("float32"),
        data["event_val"].astype("float32"),
    )

    callbacks = [
        tt.callbacks.EarlyStopping(
            patience=cfg["training"]["early_stopping_patience"]
        )
    ]

    model.fit(
        data["X_train"].astype("float32"),
        y_train,
        batch_size=cfg["training"]["batch_size"],
        epochs=cfg["training"]["epochs"],
        callbacks=callbacks,
        val_data=(data["X_val"].astype("float32"), y_val),
        verbose=False,
    )

    model.compute_baseline_hazards()

    surv = model.predict_surv_df(
        data["X_test"].astype("float32")
    )

    preds = np.zeros(
        (data["X_test"].shape[0], len(cfg["data"]["horizons_days"]))
    )

    for j, h in enumerate(cfg["data"]["horizons_days"]):
        nearest_time = surv.index[
            np.argmin(np.abs(surv.index.values - h))
        ]
        preds[:, j] = 1.0 - surv.loc[nearest_time].values

    return "DeepSurv_pycox_CoxPH", np.clip(preds, 0, 1)


def run_deephit_pycox(data, cfg):
    labtrans = LabTransDiscreteTime(
        cfg["baselines"].get("pycox_num_durations", 20)
    )

    time_train = data["time_train"].astype("float32")
    event_train = data["event_train"].astype("int64")

    time_val = data["time_val"].astype("float32")
    event_val = data["event_val"].astype("int64")

    y_train = labtrans.fit_transform(time_train, event_train)
    y_val = labtrans.transform(time_val, event_val)

    net = tt.practical.MLPVanilla(
        data["X_train"].shape[1],
        cfg["baselines"]["pycox_hidden_layers"],
        labtrans.out_features,
        batch_norm=True,
        dropout=cfg["baselines"]["pycox_dropout"],
    )

    model = DeepHitSingle(
        net,
        tt.optim.Adam,
        alpha=cfg["baselines"].get("deephit_alpha", 0.2),
        sigma=cfg["baselines"].get("deephit_sigma", 0.1),
        duration_index=labtrans.cuts,
    )

    model.optimizer.set_lr(cfg["training"]["lr"])

    callbacks = [
        tt.callbacks.EarlyStopping(
            patience=cfg["training"]["early_stopping_patience"]
        )
    ]

    model.fit(
        data["X_train"].astype("float32"),
        y_train,
        batch_size=cfg["training"]["batch_size"],
        epochs=cfg["training"]["epochs"],
        callbacks=callbacks,
        val_data=(data["X_val"].astype("float32"), y_val),
        verbose=False,
    )

    surv = model.predict_surv_df(
        data["X_test"].astype("float32")
    )

    preds = np.zeros(
        (data["X_test"].shape[0], len(cfg["data"]["horizons_days"]))
    )

    for j, h in enumerate(cfg["data"]["horizons_days"]):
        nearest_time = surv.index[
            np.argmin(np.abs(surv.index.values - h))
        ]
        preds[:, j] = 1.0 - surv.loc[nearest_time].values

    return "DeepHitSingle_pycox", np.clip(preds, 0, 1)


def run_rsf(data, cfg):
    horizons = cfg["data"]["horizons_days"]

    y_train = Surv.from_arrays(
        event=data["event_train"].astype(bool),
        time=data["time_train"].astype(float),
    )

    print("  Fitting RSF...", flush=True)

    model = RandomSurvivalForest(
        n_estimators=cfg["baselines"]["rsf_n_estimators"],
        min_samples_split=cfg["baselines"]["rsf_min_samples_split"],
        min_samples_leaf=cfg["baselines"]["rsf_min_samples_leaf"],
        max_features=cfg["baselines"]["rsf_max_features"],
        n_jobs=cfg["baselines"].get("rsf_n_jobs", -1),
        random_state=cfg["data"]["random_state"],
        verbose=cfg["baselines"].get("rsf_verbose", 0),
    )

    model.fit(data["X_train"], y_train)

    print("  Predicting RSF survival curves...", flush=True)

    surv_fns = model.predict_survival_function(data["X_test"])

    preds = np.zeros(
        (data["X_test"].shape[0], len(horizons))
    )

    for i, fn in enumerate(surv_fns):
        for j, h in enumerate(horizons):
            preds[i, j] = 1.0 - float(fn(h))

    return "RandomSurvivalForest", np.clip(preds, 0, 1)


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
    set_seed(seed)

    out = ensure_output_dirs(output_dir)

    print("\n" + "=" * 80, flush=True)
    print("Running baseline evaluation", flush=True)
    print(f"Seed: {seed}", flush=True)
    print(f"Output directory: {out}", flush=True)
    print("=" * 80, flush=True)

    data = get_flat_splits(out)

    funcs = [
        run_coxph,
        run_weibull_aft,
        run_lognormal_aft,
        run_deepsurv_pycox,
        run_deephit_pycox,
        run_rsf,
    ]

    metrics = []
    fit_times = []

    for fn in funcs:
        print("\n" + "-" * 80, flush=True)
        print(f"Running {fn.__name__}", flush=True)
        print("-" * 80, flush=True)

        start_time = time.time()

        name, preds = fn(data, cfg)

        fit_time_seconds = time.time() - start_time

        fit_times.append(
            {
                "model": name,
                "seed": seed,
                "fit_time_seconds": fit_time_seconds,
                "fit_time_minutes": fit_time_seconds / 60,
            }
        )

        model_metrics = evaluate_and_save(
            name,
            preds,
            data,
            cfg,
            out,
        )

        metrics.append(model_metrics)

        print("\nEvaluation results:", flush=True)
        print(model_metrics, flush=True)

        print(
            f"\n{name} finished in {fit_time_seconds / 60:.2f} minutes.",
            flush=True,
        )

    result = pd.concat(metrics, ignore_index=True)

    result.to_csv(
        out / "tables/published_baseline_metrics_all.csv",
        index=False,
    )

    fit_time_df = pd.DataFrame(fit_times)

    fit_time_df.to_csv(
        out / "tables/baseline_fit_times.csv",
        index=False,
    )

    print("\nBaseline metrics:", flush=True)
    print(result, flush=True)

    print("\nBaseline fit times:", flush=True)
    print(fit_time_df, flush=True)


if __name__ == "__main__":
    main()