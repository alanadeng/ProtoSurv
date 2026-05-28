import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib, pandas as pd
from utilities.config import load_config, ensure_output_dirs

def std_diff(a,b): return (a.mean() - b.mean()) / (b.std() + 1e-8)

def main():
    cfg = load_config(); out = ensure_output_dirs(cfg["paths"]["output_dir"])
    preds = pd.read_csv(out / "tables/protosurv_patient_predictions.csv")
    te = joblib.load(out / "artifacts/test.joblib")
    art = joblib.load(out / "artifacts/preprocessor.joblib")
    raw = te["raw_df"].reset_index(drop=True); raw["prototype_cluster"] = preds["prototype_cluster"]
    feats = [f for fs in art["selected_features"].values() for f in fs if f in raw.columns]
    rows = []
    for k in sorted(raw["prototype_cluster"].unique()):
        inside = raw["prototype_cluster"] == k
        for f in feats:
            a, b = raw.loc[inside,f].dropna(), raw.loc[~inside,f].dropna()
            if len(a) >= 5 and len(b) >= 5:
                d = std_diff(a,b)
                rows.append({"cluster": int(k), "feature": f, "cluster_mean": float(a.mean()), "rest_mean": float(b.mean()), "standardized_difference": float(d), "abs_standardized_difference": float(abs(d))})
    expl = pd.DataFrame(rows).sort_values(["cluster","abs_standardized_difference"], ascending=[True,False])
    expl.to_csv(out / "tables/protosurv_cluster_feature_explanations.csv", index=False)
    top = expl.groupby("cluster").head(12)
    top.to_csv(out / "tables/protosurv_top_cluster_explanations.csv", index=False)
    print(top)

if __name__ == "__main__":
    main()
