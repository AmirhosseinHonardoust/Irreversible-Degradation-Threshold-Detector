from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from . import config


def _minmax01(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.nunique(dropna=True) <= 1:
        return pd.Series(0.5, index=s.index)
    mn = float(np.nanmin(s))
    mx = float(np.nanmax(s))
    if mx - mn == 0:
        return pd.Series(0.5, index=s.index)
    return ((s - mn) / (mx - mn)).clip(0.0, 1.0)


def compute_forces(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stress, buffer, and degradation intensity for each device."""
    df = df.copy()

    # Ensure numeric types
    for c in [
        config.COL_MODEL_YEAR,
        config.COL_DAILY_USAGE,
        config.COL_CYCLES,
        config.COL_CHARGE_LIMIT,
        config.COL_HEALTH,
        config.COL_AGE_MONTHS,
        config.COL_PERF,
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Overheating flag
    if config.COL_OVERHEAT in df.columns:
        df[config.COL_OVERHEAT_FLAG] = (
            df[config.COL_OVERHEAT].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
        ).astype(float)
    else:
        df[config.COL_OVERHEAT_FLAG] = 0.0

    # Normalized scales
    df[config.COL_CYCLES_N] = _minmax01(df[config.COL_CYCLES])
    df[config.COL_USAGE_N] = _minmax01(df[config.COL_DAILY_USAGE])
    df[config.COL_AGE_N] = _minmax01(df[config.COL_AGE_MONTHS])
    df[config.COL_CHARGELIMIT_N] = _minmax01(df[config.COL_CHARGE_LIMIT])
    df[config.COL_HEALTH_N] = (pd.to_numeric(df[config.COL_HEALTH], errors="coerce") / 100.0).clip(0.0, 1.0)

    temp_flag = df[config.COL_OVERHEAT_FLAG].fillna(0.0)

    # Stress index: higher => more degradation pressure
    df[config.COL_STRESS_INDEX] = (
        0.35 * df[config.COL_CYCLES_N]
        + 0.25 * df[config.COL_USAGE_N]
        + 0.20 * df[config.COL_AGE_N]
        + 0.10 * temp_flag
        + 0.10 * (1.0 - df[config.COL_CHARGELIMIT_N])
    ).clip(0.0, 1.5)

    # Buffer index: higher => more protection margin
    df[config.COL_BUFFER_INDEX] = (
        0.40 * (1.0 - df[config.COL_CYCLES_N])
        + 0.30 * (1.0 - df[config.COL_AGE_N])
        + 0.20 * df[config.COL_CHARGELIMIT_N]
        + 0.10 * (1.0 - temp_flag)
    ).clip(0.0, 1.0)

    # Degradation intensity: stress relative to remaining health
    health_safe = df[config.COL_HEALTH_N].replace(0.0, np.nan)
    df[config.COL_DEGRADATION_INTENSITY] = (
        df[config.COL_STRESS_INDEX] / health_safe
    ).replace([np.inf, -np.inf], np.nan).fillna(df[config.COL_STRESS_INDEX])

    return df


def _assign_regimes_with_gmm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # If we don't have enough rows, default everything to Stable
    if len(df) < 3:
        df[config.COL_REGIME_ID] = 0
        df[config.COL_REGIME_LABEL] = "🟢 Stable"
        df[config.COL_THRESHOLD_SCORE] = 0.0
        return df

    X = df[[config.COL_HEALTH_N, config.COL_STRESS_INDEX]].fillna(0.0).to_numpy()

    n_components = 3 if len(df) >= 6 else 2
    gmm = GaussianMixture(n_components=n_components, random_state=42)
    gmm.fit(X)
    probs = gmm.predict_proba(X)
    labels = gmm.predict(X)

    # Map components to regimes based on mean health
    means = []
    for k in range(n_components):
        idx = labels == k
        if idx.sum() == 0:
            means.append((k, 0.0))
        else:
            means.append((k, float(df.loc[idx, config.COL_HEALTH_N].mean())))
    # Sort by mean health descending
    means_sorted = sorted(means, key=lambda t: t[1], reverse=True)
    # Best health => Stable, mid => Drifting, worst => Irreversible
    regime_map = {}
    if n_components == 2:
        regime_map[means_sorted[0][0]] = ("🟢 Stable", 0)
        regime_map[means_sorted[1][0]] = ("🔴 Irreversible", 2)
    else:
        regime_map[means_sorted[0][0]] = ("🟢 Stable", 0)
        regime_map[means_sorted[1][0]] = ("🟡 Drifting", 1)
        regime_map[means_sorted[2][0]] = ("🔴 Irreversible", 2)

    regime_labels = []
    regime_ids = []
    for lab in labels:
        name, rid = regime_map[lab]
        regime_labels.append(name)
        regime_ids.append(rid)

    df[config.COL_REGIME_ID] = regime_ids
    df[config.COL_REGIME_LABEL] = regime_labels

    # Threshold score: 1 - probability of Stable cluster
    # Identify which component is Stable
    stable_comp = [k for k, (lab, _) in regime_map.items() if lab == "🟢 Stable"][0]
    p_stable = probs[:, stable_comp]
    df[config.COL_THRESHOLD_SCORE] = (1.0 - p_stable).clip(0.0, 1.0)

    return df


def add_pseudo_irreversible_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add a pseudo-label for irreversible regime based on health and cycles.

    This is used to train a shallow Decision Tree that learns a simple,
    human-readable threshold boundary.
    """
    df = df.copy()
    h = pd.to_numeric(df[config.COL_HEALTH], errors="coerce")
    c = pd.to_numeric(df[config.COL_CYCLES], errors="coerce")

    h_q25 = h.quantile(0.25)
    c_q75 = c.quantile(0.75)

    label = (h <= h_q25) & (c >= c_q75)
    if label.sum() < 2:
        # Fallback: use only low health
        label = h <= h_q25
    if label.sum() == 0:
        # Ultimate fallback: lower half health
        label = h <= h.median()

    df[config.COL_IRREVERSIBLE_LABEL] = label.astype(int)
    return df


def compute_regimes(df: pd.DataFrame) -> pd.DataFrame:
    """Full degradation pipeline: forces + regimes + labels."""
    df2 = compute_forces(df)
    df2 = _assign_regimes_with_gmm(df2)
    df2 = add_pseudo_irreversible_label(df2)
    return df2


def get_supervised_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return feature matrix for supervised threshold model."""
    X = df.copy()
    # Ensure overheat_flag exists for safety
    if config.COL_OVERHEAT_FLAG not in X.columns:
        if config.COL_OVERHEAT in X.columns:
            X[config.COL_OVERHEAT_FLAG] = (
                X[config.COL_OVERHEAT].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
            ).astype(float)
        else:
            X[config.COL_OVERHEAT_FLAG] = 0.0

    for c in config.SUPERVISED_FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    return X[config.SUPERVISED_FEATURES].fillna(0.0)
