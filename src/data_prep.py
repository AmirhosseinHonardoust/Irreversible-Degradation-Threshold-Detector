from __future__ import annotations

import pandas as pd

from . import config, thresholds


def load_raw() -> pd.DataFrame:
    if not config.DATA_RAW.exists():
        raise FileNotFoundError(f"Raw dataset not found: {config.DATA_RAW}")
    return pd.read_csv(config.DATA_RAW)


def load_processed() -> pd.DataFrame:
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.DATA_PROCESSED_DIR / "battery_degradation_processed.parquet"
    if out_path.exists():
        return pd.read_parquet(out_path)

    df = load_raw()
    df_proc = thresholds.compute_regimes(df)
    df_proc.to_parquet(out_path, index=False)
    return df_proc
