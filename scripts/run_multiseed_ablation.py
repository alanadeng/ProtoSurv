import sys
import os
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utilities.config import load_config


def run_script(script, env):
    subprocess.run(
        [sys.executable, str(ROOT / script)],
        check=True,
        cwd=ROOT,
        env=env,
    )


def main():
    cfg = load_config()
    all_rows = []

    for seed in cfg["multiseed"]["seeds"]:
        print("\n" + "=" * 90)
        print(f"Running ablation study for seed {seed}")
        print("=" * 90)

        # Important: use the SAME folder as the full multiseed experiment,
        # because artifacts/checkpoints live in outputs/seed_x/.
        output_dir = f"outputs/seed_{seed}"

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["SEED"] = str(seed)
        env["OUTPUT_DIR"] = output_dir

        output_path = ROOT / output_dir
        artifacts_ok = (output_path / "artifacts/train.joblib").exists()
        checkpoint_ok = (output_path / "checkpoints/protosurv_best_model.pt").exists()

        # Do not retrain the full model if it already exists.
        if not artifacts_ok:
            run_script("scripts/01_prepare_data.py", env)

        if not checkpoint_ok:
            run_script("scripts/02_train_protosurv.py", env)
            run_script("scripts/03_evaluate_protosurv.py", env)

        run_script("scripts/08_run_ablation_study.py", env)

        metrics = pd.read_csv(
            output_path / "tables/ablation_metrics_all.csv"
        )
        metrics["seed"] = seed
        all_rows.append(metrics)

    out = ROOT / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(out / "multiseed_ablation_metrics_long.csv", index=False)

    metrics = [
        "auroc",
        "auprc",
        "brier",
        "c_index_using_this_horizon_risk",
        "calibration_slope",
    ]

    summary = df.groupby(["model", "horizon_days"])[metrics].agg(["mean", "std"])
    summary.to_csv(out / "multiseed_ablation_summary_by_horizon.csv")

    mean_across_horizons = (
        df
        .groupby(["model", "seed"])[metrics]
        .mean()
        .reset_index()
        .groupby("model")
        .agg(["mean", "std"])
    )
    mean_across_horizons.to_csv(out / "multiseed_ablation_mean_across_horizons.csv")

    print("Saved multiseed ablation outputs.")


if __name__ == "__main__":
    main()
