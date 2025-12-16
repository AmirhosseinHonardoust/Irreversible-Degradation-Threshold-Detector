from __future__ import annotations

import argparse
from pathlib import Path

from . import config, data_prep, thresholds
from .train_model import train_threshold_model


def cmd_prepare_data(args: argparse.Namespace) -> None:
    df = data_prep.load_processed()
    print(f"Prepared processed dataset with {len(df)} rows.")
    print("Columns:")
    print(", ".join(df.columns))


def cmd_train(args: argparse.Namespace) -> None:
    res = train_threshold_model(random_state=args.seed)
    print("Trained Decision Tree threshold model.")
    print(f"Saved to: {res['model_path']}")
    print(f"Accuracy: {res['accuracy']:.3f}")
    print(f"F1-score: {res['f1']:.3f}")
    print("\nTree rules:")
    print(res["tree_rules"])


def cmd_export_snapshot(args: argparse.Namespace) -> None:
    df = data_prep.load_processed()
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved snapshot to: {out_path}")


def cmd_show_device(args: argparse.Namespace) -> None:
    df = data_prep.load_processed()
    df = df.copy()

    if args.id is not None and config.COL_DEVICE_ID in df.columns:
        row = df.loc[df[config.COL_DEVICE_ID] == args.id]
        if row.empty:
            raise SystemExit(f"No device found with id={args.id}")
        row = row.iloc[0]
    else:
        idx = args.index if args.index is not None else 0
        if idx < 0 or idx >= len(df):
            raise SystemExit(f"Index {idx} out of range.")
        row = df.iloc[idx]

    print("Device:")
    for c in [config.COL_DEVICE_ID, config.COL_BRAND, config.COL_OS, config.COL_USAGE_TYPE]:
        if c in row.index:
            print(f"- {c}: {row[c]}")

    print("\nSignals:")
    for c in [
        config.COL_DAILY_USAGE,
        config.COL_CYCLES,
        config.COL_CHARGE_LIMIT,
        config.COL_HEALTH,
        config.COL_AGE_MONTHS,
        config.COL_OVERHEAT,
        config.COL_PERF,
    ]:
        if c in row.index:
            print(f"- {c}: {row[c]}")

    print("\nDerived:")
    for c in [
        config.COL_STRESS_INDEX,
        config.COL_BUFFER_INDEX,
        config.COL_DEGRADATION_INTENSITY,
        config.COL_REGIME_LABEL,
        config.COL_THRESHOLD_SCORE,
    ]:
        if c in row.index:
            print(f"- {c}: {row[c]}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Irreversible Degradation Threshold Detector CLI")
    sp = p.add_subparsers(dest="command", required=True)

    p1 = sp.add_parser("prepare-data", help="Compute regimes and cache processed parquet.")
    p1.set_defaults(func=cmd_prepare_data)

    p2 = sp.add_parser("train", help="Train the Decision Tree threshold model.")
    p2.add_argument("--seed", type=int, default=42)
    p2.set_defaults(func=cmd_train)

    p3 = sp.add_parser("export-snapshot", help="Export processed dataset to CSV.")
    p3.add_argument("--out", type=Path, default=config.REPORTS_METRICS_DIR / "degradation_snapshot.csv")
    p3.set_defaults(func=cmd_export_snapshot)

    p4 = sp.add_parser("show-device", help="Inspect one device by id or index.")
    p4.add_argument("--id", type=str, default=None)
    p4.add_argument("--index", type=int, default=None)
    p4.set_defaults(func=cmd_show_device)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
