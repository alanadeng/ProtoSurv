import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

def horizon_binary_labels(time, event, horizon):
    y = ((event == 1) & (time <= horizon)).astype(int)
    known = ~((event == 0) & (time < horizon))
    return y[known], known

def concordance_index(time, event, risk):
    time, event, risk = np.asarray(time), np.asarray(event).astype(int), np.asarray(risk)
    comparable, concordant = 0, 0.0
    for i in np.where(event == 1)[0]:
        valid = np.where(time > time[i])[0]
        comparable += len(valid)
        if len(valid):
            concordant += np.sum(risk[i] > risk[valid]) + 0.5 * np.sum(risk[i] == risk[valid])
    return np.nan if comparable == 0 else concordant / comparable

def calibration_slope_intercept(y_true, y_prob):
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()

    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[valid]
    y_prob = y_prob[valid]

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan, np.nan

    p = np.clip(y_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(
        penalty="l2",
        C=1e6,
        solver="liblinear",
        max_iter=100,
        tol=1e-4,
    )

    lr.fit(logit_p, y_true)

    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def evaluate_horizons(time, event, pred_risk, horizons):
    rows = []
    for j, h in enumerate(horizons):
        y, known = horizon_binary_labels(time, event, h)
        p = pred_risk[known, j]
        row = {"horizon_days": h, "n_known": int(known.sum()), "event_rate": float(y.mean())}
        if len(np.unique(y)) > 1:
            row["auroc"] = roc_auc_score(y, p)
            row["auprc"] = average_precision_score(y, p)
            row["brier"] = brier_score_loss(y, p)
            row["calibration_slope"], row["calibration_intercept"] = calibration_slope_intercept(y, p)
        else:
            row.update({"auroc": np.nan, "auprc": np.nan, "brier": np.nan, "calibration_slope": np.nan, "calibration_intercept": np.nan})
        row["c_index_using_this_horizon_risk"] = concordance_index(time, event, pred_risk[:, j])
        rows.append(row)
    return pd.DataFrame(rows)

def cluster_summary(membership, event, time, horizons):
    cluster = membership.argmax(axis=1)
    rows = []
    for k in sorted(np.unique(cluster)):
        idx = cluster == k
        row = {"cluster": int(k), "n": int(idx.sum()), "event_rate_overall": float(event[idx].mean()), "median_followup_days": float(np.median(time[idx]))}
        for h in horizons:
            row[f"mace_rate_{h}d"] = float(((event[idx] == 1) & (time[idx] <= h)).mean())
        rows.append(row)
    return pd.DataFrame(rows)
