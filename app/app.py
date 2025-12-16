import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import joblib

# ----------------------------
# Path / imports
# ----------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import config, data_prep, thresholds  # noqa: E402


# ----------------------------
# Caching
# ----------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return data_prep.load_processed()


@st.cache_resource
def load_tree_model():
    if getattr(config, "TREE_MODEL_PATH", None) and config.TREE_MODEL_PATH.exists():
        return joblib.load(config.TREE_MODEL_PATH)
    return None


# ----------------------------
# Helpers
# ----------------------------
def _safe_float(x, default=np.nan) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def _device_options(df: pd.DataFrame):
    opts = []
    for i, r in df.reset_index(drop=True).iterrows():
        dev = r.get(config.COL_DEVICE_ID, f"row_{i}")
        brand = r.get(config.COL_BRAND, "")
        regime = r.get(config.COL_REGIME_LABEL, "")
        opts.append(f"[{i}] {dev} | {brand} | {regime}")
    return opts


def _stress_table(row: pd.Series) -> pd.DataFrame:
    # these are normalized driver contributions used in the stress computation
    data = [
        {"Driver": "Cycles", "Contribution": _safe_float(row.get(config.COL_CYCLES_N, np.nan))},
        {"Driver": "Usage Intensity", "Contribution": _safe_float(row.get(config.COL_USAGE_N, np.nan))},
        {"Driver": "Age", "Contribution": _safe_float(row.get(config.COL_AGE_N, np.nan))},
        {
            "Driver": "Charging Policy (1 - protection)",
            "Contribution": _safe_float(1.0 - _safe_float(row.get(config.COL_CHARGELIMIT_N, np.nan))),
        },
        {"Driver": "Overheating Flag", "Contribution": _safe_float(row.get(config.COL_OVERHEAT_FLAG, np.nan))},
    ]
    df = pd.DataFrame(data)
    # keep within [0,1] for a cleaner chart
    df["Contribution"] = pd.to_numeric(df["Contribution"], errors="coerce").clip(0.0, 1.0)
    return df


def _ensure_columns(df: pd.DataFrame, required: list[str]) -> tuple[bool, list[str]]:
    missing = [c for c in required if c not in df.columns]
    return (len(missing) == 0, missing)


def _format_metric(value, fmt="{:.3f}", fallback="—"):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return fallback
    try:
        return fmt.format(float(value))
    except Exception:
        return fallback


# ----------------------------
# App
# ----------------------------
def main() -> None:
    st.set_page_config(
        page_title="Irreversible Degradation Threshold Detector",
        layout="wide",
    )

    st.title("Irreversible Degradation Threshold Detector")
    st.caption("Batteries don’t die suddenly. They cross invisible thresholds into irreversible regimes.")

    df = load_data()

    if df is None or df.empty:
        st.error("Processed dataset is empty. Run `python -m src.cli prepare-data` first.")
        return

    # Quick sanity check: make sure core engineered columns exist (they should after prepare-data)
    ok, missing = _ensure_columns(
        df,
        [
            config.COL_HEALTH,
            config.COL_STRESS_INDEX,
            config.COL_REGIME_LABEL,
            config.COL_THRESHOLD_SCORE,
        ],
    )
    if not ok:
        st.warning(
            "Your processed dataset is missing expected engineered columns. "
            "Please re-run `python -m src.cli prepare-data`.\n\n"
            f"Missing: {', '.join(missing)}"
        )

    tree_model = load_tree_model()

    tab1, tab2, tab3 = st.tabs(["Battery Diagnostic", "Threshold Explorer", "Scenario Stress Test"])

    # ----------------------------
    # TAB 1 — Battery Diagnostic
    # ----------------------------
    with tab1:
        st.subheader("Battery Diagnostic")

        left, right = st.columns([2, 1])
        with left:
            opts = _device_options(df)
            choice = st.selectbox("Select a device", opts, index=0)
            idx = int(choice.split("]")[0].replace("[", "").strip())
        with right:
            st.info(
                "This view explains the **current regime** of a single device and its proximity to "
                "the irreversible degradation threshold."
            )

        row = df.iloc[idx]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Battery Health (%)", _format_metric(row.get(config.COL_HEALTH, np.nan), "{:.1f}"))
        c2.metric("Regime", str(row.get(config.COL_REGIME_LABEL, "—")))
        c3.metric("Threshold Score", _format_metric(row.get(config.COL_THRESHOLD_SCORE, np.nan), "{:.3f}"))
        c4.metric("Stress Index", _format_metric(row.get(config.COL_STRESS_INDEX, np.nan), "{:.3f}"))

        # Tree probability (if trained)
        if tree_model is not None:
            try:
                X = thresholds.get_supervised_features(pd.DataFrame([row]))
                prob = float(tree_model.predict_proba(X)[0][1])
                st.metric("Tree P(Irreversible)", f"{prob:.3f}")
            except Exception as e:
                st.warning(f"Tree model loaded, but prediction failed: {e}")
        else:
            st.warning("Decision Tree threshold model not trained yet. Run `python -m src.cli train`.")

        st.markdown("### Degradation Driver Breakdown")
        st.write(
            "This chart decomposes the **Stress Index** into normalized driver contributions. "
            "Higher values indicate stronger contribution to degradation pressure."
        )

        stress_df = _stress_table(row)

        bar = (
            alt.Chart(stress_df)
            .mark_bar()
            .encode(
                x=alt.X("Contribution:Q", scale=alt.Scale(domain=[0, 1]), title="Contribution (0–1)"),
                y=alt.Y("Driver:N", sort=None, title="Driver"),
                tooltip=[
                    alt.Tooltip("Driver:N"),
                    alt.Tooltip("Contribution:Q", format=".3f"),
                ],
            )
        )
        st.altair_chart(bar, use_container_width=True)

        st.markdown("### Raw Record (Debug)")
        with st.expander("Show raw row"):
            st.dataframe(pd.DataFrame(row).T, width="stretch")

    # ----------------------------
    # TAB 2 — Threshold Explorer
    # ----------------------------
    with tab2:
        st.subheader("Threshold Explorer")
        st.markdown(
            "This view visualizes operating regimes in the space of **battery health vs stress index**.\n\n"
            "- Regimes are discovered via a **Gaussian Mixture Model (GMM)** in `(health, stress)` space.\n"
            "- Clusters are mapped to **Stable / Drifting / Irreversible** based on mean health.\n"
            "- **Threshold Score** is a continuous signal: closer to 1 means nearer to (or inside) non-stable regimes."
        )

        color_by = st.selectbox("Color by", ["Regime", "Threshold Score"], index=0)

        plot_df = df.copy()

        # Ensure numeric types for plotting
        plot_df[config.COL_STRESS_INDEX] = pd.to_numeric(plot_df[config.COL_STRESS_INDEX], errors="coerce")
        plot_df[config.COL_HEALTH] = pd.to_numeric(plot_df[config.COL_HEALTH], errors="coerce")
        plot_df[config.COL_THRESHOLD_SCORE] = pd.to_numeric(plot_df[config.COL_THRESHOLD_SCORE], errors="coerce")

        if color_by == "Regime":
            color_enc = alt.Color(f"{config.COL_REGIME_LABEL}:N", title="Regime")
        else:
            color_enc = alt.Color(
                f"{config.COL_THRESHOLD_SCORE}:Q",
                title="Threshold Score",
                scale=alt.Scale(scheme="redyellowgreen"),
            )

        tooltip_fields = [
            config.COL_DEVICE_ID,
            config.COL_BRAND,
            config.COL_OS,
            config.COL_USAGE_TYPE,
            config.COL_STRESS_INDEX,
            config.COL_HEALTH,
            config.COL_REGIME_LABEL,
            config.COL_THRESHOLD_SCORE,
        ]
        tooltip_fields = [c for c in tooltip_fields if c in plot_df.columns]

        chart = (
            alt.Chart(plot_df.dropna(subset=[config.COL_STRESS_INDEX, config.COL_HEALTH]))
            .mark_circle(size=90)
            .encode(
                x=alt.X(f"{config.COL_STRESS_INDEX}:Q", title="Stress Index"),
                y=alt.Y(f"{config.COL_HEALTH}:Q", title="Battery Health (%)"),
                color=color_enc,
                tooltip=tooltip_fields,
            )
            .interactive()
        )

        st.altair_chart(chart, use_container_width=True)

        with st.expander("Show processed data"):
            # Arrow-safe display (avoid mixed dtypes surprises)
            st.dataframe(plot_df.astype(str), width="stretch")

    # ----------------------------
    # TAB 3 — Scenario Stress Test
    # ----------------------------
    with tab3:
        st.subheader("Scenario Stress Test")
        st.markdown(
            "Simulate changes in usage, cycles, charging policy, and age to see how the **regime** and "
            "**threshold proximity** shift for a single device.\n\n"
            "**Important:** this is a **counterfactual view** of regime/threshold behavior, not a "
            "precise forecast of future health readings."
        )

        idx = st.number_input("Row index", min_value=0, max_value=int(len(df) - 1), value=0, step=1)
        idx = int(idx)

        base_row = df.iloc[idx].copy()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            delta_usage = st.slider("Δ Daily Usage (hours)", -4.0, 4.0, 0.0, 0.5)
        with c2:
            delta_cycles = st.slider("Δ Charging Cycles", -200, 200, 0, 10)
        with c3:
            delta_age = st.slider("Δ Age (months)", -12, 24, 0, 1)
        with c4:
            default_limit = int(_safe_float(base_row.get(config.COL_CHARGE_LIMIT, 100), 100))
            new_charge_limit = st.slider("New Charge Limit (%)", 50, 100, default_limit, 1)

        overheat_opt = st.selectbox(
            "Overheating issues",
            ["Keep as is", "Force Yes", "Force No"],
            index=0,
        )

        if st.button("Run Scenario"):
            # Build modified cohort so normalizations/regimes remain cohort-relative
            df_sim = df.copy()

            # 🔥 IMPORTANT: make editable numeric columns float to avoid dtype warnings
            for c in [
                config.COL_DAILY_USAGE,
                config.COL_CYCLES,
                config.COL_AGE_MONTHS,
                config.COL_CHARGE_LIMIT,
            ]:
                if c in df_sim.columns:
                    df_sim[c] = pd.to_numeric(df_sim[c], errors="coerce").astype(float)

            r = base_row.copy()

            # Apply edits safely
            if config.COL_DAILY_USAGE in r.index:
                r[config.COL_DAILY_USAGE] = _safe_float(r[config.COL_DAILY_USAGE], 0.0) + float(delta_usage)
            if config.COL_CYCLES in r.index:
                r[config.COL_CYCLES] = _safe_float(r[config.COL_CYCLES], 0.0) + float(delta_cycles)
            if config.COL_AGE_MONTHS in r.index:
                r[config.COL_AGE_MONTHS] = _safe_float(r[config.COL_AGE_MONTHS], 0.0) + float(delta_age)
            if config.COL_CHARGE_LIMIT in r.index:
                r[config.COL_CHARGE_LIMIT] = float(new_charge_limit)

            if overheat_opt == "Force Yes":
                r[config.COL_OVERHEAT] = "Yes"
            elif overheat_opt == "Force No":
                r[config.COL_OVERHEAT] = "No"

            # ✅ Column-by-column assignment (no warnings, future-safe)
            for col in df_sim.columns:
                if col in r.index:
                    df_sim.at[df_sim.index[idx], col] = r[col]

            # Recompute full pipeline on modified cohort
            df_sim = thresholds.compute_regimes(df_sim)

            before = df.iloc[idx]
            after = df_sim.iloc[idx]

            b1, b2, b3 = st.columns(3)
            b1.metric("Stress Index (Before)", _format_metric(before.get(config.COL_STRESS_INDEX), "{:.3f}"))
            b2.metric("Stress Index (After)", _format_metric(after.get(config.COL_STRESS_INDEX), "{:.3f}"))

            delta_stress = _safe_float(after.get(config.COL_STRESS_INDEX), np.nan) - _safe_float(
                before.get(config.COL_STRESS_INDEX), np.nan
            )
            b3.metric("Δ Stress Index", _format_metric(delta_stress, "{:+.3f}"))

            z1, z2 = st.columns(2)
            z1.metric("Regime (Before)", str(before.get(config.COL_REGIME_LABEL, "—")))
            z2.metric("Regime (After)", str(after.get(config.COL_REGIME_LABEL, "—")))

            t1, t2, t3 = st.columns(3)
            t1.metric("Threshold Score (Before)", _format_metric(before.get(config.COL_THRESHOLD_SCORE), "{:.3f}"))
            t2.metric("Threshold Score (After)", _format_metric(after.get(config.COL_THRESHOLD_SCORE), "{:.3f}"))

            delta_thr = _safe_float(after.get(config.COL_THRESHOLD_SCORE), np.nan) - _safe_float(
                before.get(config.COL_THRESHOLD_SCORE), np.nan
            )
            t3.metric("Δ Threshold Score", _format_metric(delta_thr, "{:+.3f}"))

            if tree_model is not None:
                try:
                    X_before = thresholds.get_supervised_features(pd.DataFrame([before]))
                    X_after = thresholds.get_supervised_features(pd.DataFrame([after]))
                    p_before = float(tree_model.predict_proba(X_before)[0][1])
                    p_after = float(tree_model.predict_proba(X_after)[0][1])

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Tree P(Irreversible) Before", f"{p_before:.3f}")
                    m2.metric("Tree P(Irreversible) After", f"{p_after:.3f}")
                    m3.metric("Δ P(Irreversible)", f"{(p_after - p_before):+.3f}")
                except Exception as e:
                    st.warning(f"Tree model prediction failed in scenario mode: {e}")
            else:
                st.info("Train the Decision Tree model to see P(Irreversible) changes.")

            st.markdown("### Scenario Comparison (Raw)")

            comp = pd.DataFrame(
                {
                    "Metric": [
                        "Daily Usage (h)",
                        "Charging Cycles",
                        "Charge Limit (%)",
                        "Age (months)",
                        "Overheating",
                    ],
                    "Before": [
                        before.get(config.COL_DAILY_USAGE, np.nan),
                        before.get(config.COL_CYCLES, np.nan),
                        before.get(config.COL_CHARGE_LIMIT, np.nan),
                        before.get(config.COL_AGE_MONTHS, np.nan),
                        str(before.get(config.COL_OVERHEAT, "")),
                    ],
                    "After": [
                        after.get(config.COL_DAILY_USAGE, np.nan),
                        after.get(config.COL_CYCLES, np.nan),
                        after.get(config.COL_CHARGE_LIMIT, np.nan),
                        after.get(config.COL_AGE_MONTHS, np.nan),
                        str(after.get(config.COL_OVERHEAT, "")),
                    ],
                }
            )

            # Arrow-safe display: mixed strings + numbers -> stringify the final table
            comp = comp.replace({np.nan: ""})
            st.dataframe(comp.astype(str), width="stretch")



if __name__ == "__main__":
    main()
