import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib, torch, pandas as pd
from utilities.config import load_config, ensure_output_dirs
from utilities.seed import set_seed
from data.dataset import MultiViewSurvivalDataset
from model.protosurv import ProtoSurvT2D
from utilities.train_utils import fit_model
from utilities.visualization import plot_training_history
import time

def main():
    cfg = load_config()
    set_seed(cfg["data"]["random_state"])

    out = ensure_output_dirs(cfg["paths"]["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    art = joblib.load(out / "artifacts/preprocessor.joblib")

    tr = joblib.load(out / "artifacts/train.joblib")
    va = joblib.load(out / "artifacts/val.joblib")

    tr_ds = MultiViewSurvivalDataset(
        tr["X_groups"],
        tr["y"],
        tr["mask"],
        tr["time"],
        tr["event"],
        tr["ids"],
    )

    va_ds = MultiViewSurvivalDataset(
        va["X_groups"],
        va["y"],
        va["mask"],
        va["time"],
        va["event"],
        va["ids"],
    )

    m = ProtoSurvT2D(
        art["input_dims"],
        cfg["model"]["latent_dim"],
        cfg["model"]["group_hidden_dim"],
        cfg["model"]["hidden_dim"],
        cfg["model"]["n_prototypes"],
        len(cfg["data"]["horizons_days"]),
        cfg["model"]["dropout"],
        cfg["model"]["temperature"],
    ).to(device)

    start_time = time.time()

    m, hist = fit_model(
        m,
        tr_ds,
        va_ds,
        device,
        cfg,
    )

    fit_time_seconds = time.time() - start_time

    torch.save(
        {
            "model_state_dict": m.state_dict(),
            "input_dims": art["input_dims"],
            "model_cfg": cfg["model"],
            "horizons_days": cfg["data"]["horizons_days"],
            "fit_time_seconds": fit_time_seconds,
            "fit_time_minutes": fit_time_seconds / 60,
        },
        out / "checkpoints/protosurv_best_model.pt",
    )

    hdf = pd.DataFrame(hist)

    hdf.to_csv(
        out / "tables/protosurv_training_history.csv",
        index=False,
    )

    plot_training_history(
        hdf,
        out / "figures/protosurv_training_history.png",
    )

    fit_time_df = pd.DataFrame(
        [
            {
                "model": "ProtoSurvT2D",
                "seed": cfg["data"]["random_state"],
                "fit_time_seconds": fit_time_seconds,
                "fit_time_minutes": fit_time_seconds / 60,
                "n_epochs_trained": len(hdf),
                "best_val_loss": hdf["val_loss"].min(),
            }
        ]
    )

    fit_time_df.to_csv(
        out / "tables/protosurv_fit_time.csv",
        index=False,
    )

    print("\nProtoSurv fit time:")
    print(fit_time_df)

if __name__ == "__main__":
    main()
