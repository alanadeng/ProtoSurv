import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from utilities.config import load_config, ensure_output_dirs
from utilities.feature_groups import infer_feature_groups, feature_summary
from utilities.preprocessing import fit_group_preprocessor, make_discrete_time_targets

def main():
    cfg = load_config()
    out = ensure_output_dirs(cfg["paths"]["output_dir"])
    df = pd.read_csv(cfg["paths"]["data_csv"])
    idc, evc, fuc, ttc = cfg["columns"]["id_col"], cfg["columns"]["event_col"], cfg["columns"]["followup_col"], cfg["columns"]["time_to_event_col"]
    df["_time"] = df[ttc].fillna(df[fuc])
    df["_event"] = df[evc].astype(int)
    exclude = [idc, evc, fuc, ttc, "_time", "_event"]
    groups = infer_feature_groups(
        df.columns.tolist(),
        exclude,
        data_dictionary_path=cfg["paths"]["data_dictionary_xlsx"],
    )
    feature_summary(groups).to_csv(out / "tables/feature_groups.csv", index=False)
    train_val, test = train_test_split(df, test_size=cfg["data"]["test_size"], random_state=cfg["data"]["random_state"], stratify=df["_event"])
    train, val = train_test_split(train_val, test_size=cfg["data"]["val_size"], random_state=cfg["data"]["random_state"], stratify=train_val["_event"])
    pp = fit_group_preprocessor(
        train,
        groups,
        cfg["data"]["min_feature_nonmissing_rate"],
        random_state=cfg["data"]["random_state"],
    )
    joblib.dump({"preprocessor": pp, "feature_groups": groups, "selected_features": pp.selected_features, "input_dims": pp.input_dims}, out / "artifacts/preprocessor.joblib")
    for name, split_df in [("train", train), ("val", val), ("test", test)]:
        X = pp.transform(split_df)
        y, mask = make_discrete_time_targets(split_df["_time"].values, split_df["_event"].values, cfg["data"]["horizons_days"])
        joblib.dump({"X_groups": X, "y": y, "mask": mask, "time": split_df["_time"].values, "event": split_df["_event"].values, "ids": split_df[idc].values if idc in split_df.columns else None, "raw_df": split_df}, out / f"artifacts/{name}.joblib")
    print("Prepared train/val/test artifacts.")

if __name__ == "__main__":
    main()
