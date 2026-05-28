import sys
import os
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utilities.config import load_config
def main():
    cfg = load_config()
    all_rows = []
    for seed in cfg["multiseed"]["seeds"]:
        print("\n" + "="*90); print(f"Running seed {seed}"); print("="*90)
        output_dir = f"outputs/seed_{seed}"
        env = os.environ.copy(); env["PYTHONPATH"] = str(ROOT); env["SEED"] = str(seed); env["OUTPUT_DIR"] = output_dir
        for s in [
            "scripts/01_prepare_data.py",
            "scripts/02_train_protosurv.py",
            "scripts/03_evaluate_protosurv.py",
            "scripts/04_run_baselines.py",
            "scripts/06_compare_models.py",
        ]:
            print("\n" + "-" * 80)
            print(f"Running script: {s}")
            print("-" * 80)

            subprocess.run(
                [sys.executable, str(ROOT / s)],
                check=True,
                cwd=ROOT,
                env=env,
            )
        comp = pd.read_csv(ROOT/output_dir/"tables/model_comparison_long.csv")
        comp["seed"] = seed
        all_rows.append(comp)
    out = ROOT/"outputs"; out.mkdir(parents=True, exist_ok=True)
    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(out/"multiseed_model_comparison_long.csv", index=False)
    metrics = ["auroc","auprc","brier","c_index_using_this_horizon_risk","calibration_slope"]
    df.groupby(["model","horizon_days"])[metrics].agg(["mean","std"]).to_csv(out/"multiseed_model_comparison_summary.csv")
    df.groupby(["model","seed"])[["auroc","auprc","brier","c_index_using_this_horizon_risk"]].mean().reset_index().groupby("model").agg(["mean","std"]).to_csv(out/"multiseed_mean_across_horizons.csv")
    print("Saved multiseed outputs.")

if __name__ == "__main__":
    main()
