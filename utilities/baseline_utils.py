import numpy as np
import pandas as pd
import joblib

def flatten_group_arrays(X_groups):
    return np.concatenate([X_groups[g] for g in sorted(X_groups.keys())], axis=1)

def get_flat_splits(output_dir):
    train = joblib.load(output_dir / "artifacts/train.joblib")
    val = joblib.load(output_dir / "artifacts/val.joblib")
    test = joblib.load(output_dir / "artifacts/test.joblib")
    prep = joblib.load(output_dir / "artifacts/preprocessor.joblib")
    return {
        "X_train": flatten_group_arrays(train["X_groups"]),
        "X_val": flatten_group_arrays(val["X_groups"]),
        "X_test": flatten_group_arrays(test["X_groups"]),
        "y_train": train["y"], "y_val": val["y"], "y_test": test["y"],
        "mask_train": train["mask"], "mask_val": val["mask"], "mask_test": test["mask"],
        "time_train": train["time"], "time_val": val["time"], "time_test": test["time"],
        "event_train": train["event"], "event_val": val["event"], "event_test": test["event"],
        "ids_test": test["ids"],
        "raw_train": train["raw_df"], "raw_val": val["raw_df"], "raw_test": test["raw_df"],
        "preprocessor": prep,
    }

def horizon_known_binary(time, event, horizon):
    y = ((event == 1) & (time <= horizon)).astype(int)
    known = ~((event == 0) & (time < horizon))
    return y, known

def save_prediction_table(out_path, model_name, ids, time, event, risk, horizons):
    df = pd.DataFrame({"ID": ids, "time": time, "event": event, "model": model_name})
    for j, h in enumerate(horizons):
        df[f"risk_{h}d"] = risk[:, j]
    df.to_csv(out_path, index=False)
    return df
