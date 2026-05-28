from dataclasses import dataclass
import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class GroupPreprocessor:
    feature_groups: dict
    imputers: dict
    scalers: dict
    selected_features: dict

    def transform(self, df):
        out = {}

        for g, feats in self.selected_features.items():
            X = df[feats].replace([np.inf, -np.inf], np.nan)

            # Missingness indicators.
            missing = X.isna().astype(float)

            # MICE imputation.
            X_imp = self.imputers[g].transform(X)

            # Standardization after imputation.
            X_scaled = self.scalers[g].transform(X_imp)

            # Final input = imputed/scaled values + missingness indicators.
            out[g] = np.concatenate(
                [X_scaled, missing.values],
                axis=1
            ).astype("float32")

        return out

    @property
    def input_dims(self):
        return {
            g: len(feats) * 2
            for g, feats in self.selected_features.items()
        }


def fit_group_preprocessor(
    train_df,
    feature_groups,
    min_feature_nonmissing_rate=0.05,
    random_state=42,
):
    imputers = {}
    scalers = {}
    selected = {}

    for g, feats in feature_groups.items():

        kept = [
            f for f in feats
            if (
                f in train_df.columns
                and train_df[f].notna().mean() >= min_feature_nonmissing_rate
            )
        ]

        if not kept:
            continue

        X = train_df[kept].replace([np.inf, -np.inf], np.nan)

        imputer = IterativeImputer(
            max_iter=10,
            random_state=random_state,
            initial_strategy="median",
            sample_posterior=False,
            skip_complete=True,
        )

        X_imp = imputer.fit_transform(X)

        scaler = StandardScaler()
        scaler.fit(X_imp)

        imputers[g] = imputer
        scalers[g] = scaler
        selected[g] = kept

    return GroupPreprocessor(
        feature_groups=feature_groups,
        imputers=imputers,
        scalers=scalers,
        selected_features=selected,
    )


def make_discrete_time_targets(time, event, horizons):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)

    y = np.zeros(
        (len(time), len(horizons)),
        dtype="float32"
    )

    mask = np.ones_like(
        y,
        dtype="float32"
    )

    for j, h in enumerate(horizons):
        y[:, j] = (
            (event == 1)
            & (time <= h)
        ).astype("float32")

        mask[:, j] = ~(
            (event == 0)
            & (time < h)
        )

    return y, mask.astype("float32")