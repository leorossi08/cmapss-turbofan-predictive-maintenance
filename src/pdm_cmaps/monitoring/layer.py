"""Monitoring layer: tuned XGBoost RUL + CQR intervals + hysteresis criticality + alerts and reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pdm_cmaps.config import DEFAULT_RESULTS_DIR
from pdm_cmaps.data.features import CausalFeatureEngineer
from pdm_cmaps.data.loader import CMapssLoader
from pdm_cmaps.data.splits import split_engine_units
from pdm_cmaps.detection.multivariate import MultivariateResidualMonitor
from pdm_cmaps.detection.regime import RegimeDecoupler
from pdm_cmaps.detection.virtual_sensor import VirtualSensor
from pdm_cmaps.domain.rul import compute_piecewise_rul
from pdm_cmaps.domain.schema import (
    DEFAULT_HEALTHY_CYCLE_LIMIT,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RUL_CAP,
    SETTING_COLUMNS,
)
from pdm_cmaps.modeling.registry import get_model
from pdm_cmaps.monitoring.alerts import (
    CRITICAL,
    LEVEL_NAMES,
    WARNING,
    CriticalityPolicy,
    apply_hysteresis_to_timeline,
    build_alert_timeline,
    cost_table,
    evaluate_strategies,
    flicker_metrics,
    generate_alert_events,
)
from pdm_cmaps.monitoring.reports import build_facts, render_report
from pdm_cmaps.monitoring.uncertainty import (
    ConformalRULInterval,
    apply_cqr_interval,
    fit_cqr_from_quantiles,
    interval_metrics,
)
from pdm_cmaps.protocol import (
    CONFORMAL_ALPHA,
    HYSTERESIS_BAND,
    MEWMA_CALIBRATION_NATIVE,
    TEST_RATIO,
    TUNED_XGBOOST_PARAMS,
)

# T² limit on real engines: "synthetic" (post hoc amendment of 2026-11-18); the class default stays "empirical".
MEWMA_CALIBRATION_MONITORING = MEWMA_CALIBRATION_NATIVE


def _n_regimes(subset: str) -> int:
    """FD002 and FD004 fly six operating conditions; FD001 and FD003, one."""
    return 6 if subset.upper() in {"FD002", "FD004"} else 1


def _policy_grid(base: CriticalityPolicy) -> dict[str, CriticalityPolicy]:
    """Sensitivity grid of the thresholds: critical at 10/15/20 cycles (x2, x4 for the others)."""
    grid = {}
    for crit in (10.0, 15.0, 20.0):
        grid[f"critical<={int(crit)}"] = CriticalityPolicy(
            attention=4 * crit, warning=2 * crit, critical=crit, persistence=base.persistence
        )
    return grid


def _regime_frames(
    train: pd.DataFrame,
    evalf: pd.DataFrame,
    sensors: list[str],
    n_regimes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Regime-standardized sensors (fit on train only) plus regime one-hot columns."""
    dec = RegimeDecoupler(n_clusters=n_regimes).fit(train)
    tr, ev = dec.transform(train), dec.transform(evalf)
    dec.fit_sensor_scaler(tr, sensors)
    tr, ev = dec.standardize_sensors(tr, sensors), dec.standardize_sensors(ev, sensors)
    cols = [f"{s}_norm" for s in sensors]
    for r in range(n_regimes if n_regimes > 1 else 0):
        for f in (tr, ev):
            f[f"regime_{r}"] = (f["regime_id"] == r).astype(float)
        cols.append(f"regime_{r}")
    return tr, ev, [*cols, *SETTING_COLUMNS, "cycle"]


def _prepare_rul_frames(
    train: pd.DataFrame,
    evalf: pd.DataFrame,
    sensors: list[str],
    n_regimes: int,
    params: dict,
    healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Builds training and evaluation RUL feature frames without leakage (fit on train only)."""
    if params["representation"] == "regime":
        tr, ev, cols = _regime_frames(train, evalf, sensors, n_regimes)
        sens = [c for c in cols if c.endswith("_norm")]
    else:
        tr, ev, cols, sens = train, evalf, [*sensors, *SETTING_COLUMNS, "cycle"], sensors
    if params["temporal"]:
        windows = tuple(sorted({5, 10, int(params["window"])}))
        eng = CausalFeatureEngineer(sens, windows=windows).fit(tr, healthy_cycle_limit)
        tr_fe, ev_fe = eng.transform(tr), eng.transform(ev)
        cols = [*cols, *[c for c in tr_fe.columns if c not in tr.columns]]
        return tr_fe, ev_fe, cols
    return (
        tr.sort_values(["unit_id", "cycle"]).reset_index(drop=True),
        ev.sort_values(["unit_id", "cycle"]).reset_index(drop=True),
        cols,
    )


def _make_quantile_xgboost(q: float, params: dict, seed: int, n_jobs: int = -1):
    """Quantile XGBoost regressor sharing the frozen hyperparameters of the tuned model."""
    h = dict(params.get("hyper", {}))
    return get_model(
        "xgboost",
        random_state=seed,
        objective="reg:quantileerror",
        quantile_alpha=q,
        tree_method="hist",
        n_estimators=h.get("n_estimators", 300),
        max_depth=h.get("max_depth", 6),
        learning_rate=h.get("learning_rate", 0.05),
        subsample=h.get("subsample", 0.8),
        colsample_bytree=h.get("colsample_bytree", 0.8),
        min_child_weight=h.get("min_child_weight", 3),
        reg_lambda=h.get("reg_lambda", 1.0),
        n_jobs=n_jobs,
    )


def _fit_predict_xgboost(
    train: pd.DataFrame,
    evalf: pd.DataFrame,
    cols: list[str],
    params: dict,
    seed: int,
    alpha: float,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point, alpha/2 and 1-alpha/2 quantile predictions for `evalf`, clipped to the RUL range."""
    X = train[cols].to_numpy(dtype=float)
    y = train["RUL"].to_numpy(dtype=float)
    X_eval = evalf[cols].to_numpy(dtype=float)
    models = (
        get_model("xgboost", random_state=seed, n_jobs=n_jobs, **dict(params["hyper"])),
        _make_quantile_xgboost(alpha / 2.0, params, seed, n_jobs),
        _make_quantile_xgboost(1.0 - alpha / 2.0, params, seed, n_jobs),
    )
    point, q_lo, q_hi = (np.clip(model.fit(X, y).predict(X_eval), 0.0, DEFAULT_RUL_CAP) for model in models)
    return point, q_lo, q_hi


def _tuned_xgboost_oof_and_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sensors: list[str],
    n_regimes: int,
    params: dict,
    seed: int,
    alpha: float = CONFORMAL_ALPHA,
    healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
    n_splits: int = 5,
    n_jobs: int = -1,
) -> dict:
    """5-fold grouped OOF and holdout predictions (point + alpha/2 and 1-alpha/2 quantiles) without leakage."""
    oof_parts = []
    splitter = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in splitter.split(train_df, groups=train_df["unit_id"]):
        tr_fold = train_df.iloc[tr_idx].reset_index(drop=True)
        va_fold = train_df.iloc[va_idx].reset_index(drop=True)
        tr_f, va_f, cols_f = _prepare_rul_frames(tr_fold, va_fold, sensors, n_regimes, params, healthy_cycle_limit)
        part = va_f[["unit_id", "cycle", "RUL"]].copy()
        part["oof_point"], part["oof_q_lo"], part["oof_q_hi"] = _fit_predict_xgboost(
            tr_f, va_f, cols_f, params, seed, alpha, n_jobs
        )
        oof_parts.append(part)

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    tr_full, te_full, cols = _prepare_rul_frames(train_df, test_df, sensors, n_regimes, params, healthy_cycle_limit)
    pred_point, pred_q_lo, pred_q_hi = _fit_predict_xgboost(tr_full, te_full, cols, params, seed, alpha, n_jobs)

    return {
        "tr_meta": oof_df[["unit_id", "cycle", "RUL"]].reset_index(drop=True),
        "te_meta": te_full[["unit_id", "cycle", "RUL"]].reset_index(drop=True),
        "oof_point": oof_df["oof_point"].to_numpy(dtype=float),
        "oof_q_lo": oof_df["oof_q_lo"].to_numpy(dtype=float),
        "oof_q_hi": oof_df["oof_q_hi"].to_numpy(dtype=float),
        "pred_point": pred_point,
        "pred_q_lo": pred_q_lo,
        "pred_q_hi": pred_q_hi,
    }


def compute_fleet_alarms(train_df: pd.DataFrame, test_df: pd.DataFrame, subset: str, seed: int, healthy_cycle_limit: int):
    """T50 SPC: regimes + virtual sensor + EWMA alarms on the test engines."""
    n_regimes = _n_regimes(subset)
    regimes = RegimeDecoupler(n_clusters=n_regimes, random_state=seed).fit(train_df)
    virtual = VirtualSensor(
        target_sensor="T50",
        mode="exogenous",
        ewma_alpha=0.10,
        min_consecutive_breaches=2,
        healthy_cycle_limit=healthy_cycle_limit,
        random_state=seed,
    )
    trace, per_engine, summary = virtual.evaluate(regimes.transform(train_df), regimes.transform(test_df))
    alarms = {int(r.unit_id): (None if pd.isna(r.first_alarm_cycle) else int(r.first_alarm_cycle)) for r in per_engine.itertuples()}
    return alarms, trace, summary


def compute_monitoring(
    subset: str,
    seed: int = DEFAULT_RANDOM_STATE,
    healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
    alpha: float = CONFORMAL_ALPHA,
    policy: CriticalityPolicy | None = None,
    loader: CMapssLoader | None = None,
    mewma_calibration: str = MEWMA_CALIBRATION_MONITORING,
    conformal_method: str = "cqr",
    hysteresis_band: float = HYSTERESIS_BAND,
    n_jobs: int = -1,
    params: dict | None = None,
) -> dict:
    """Computes the whole final monitoring layer for one (subset, seed), without writing files."""
    if conformal_method not in {"cqr", "mondrian"}:
        raise ValueError("conformal_method must be 'cqr' or 'mondrian'")
    subset_key = subset.upper()
    policy = policy or CriticalityPolicy()
    loader = loader or CMapssLoader()
    frame = loader.load(subset_key)
    frame["RUL"] = compute_piecewise_rul(frame)
    train_units, test_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=seed)
    train_df = frame.loc[frame["unit_id"].isin(train_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    test_df = frame.loc[frame["unit_id"].isin(test_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    sensors = loader.informative_sensors(train_df)
    n_regimes = _n_regimes(subset_key)
    rul_params = params if params is not None else TUNED_XGBOOST_PARAMS[subset_key]

    # Tuned XGBoost RUL + 5-fold grouped OOF conformal calibration (no leakage)
    bundle = _tuned_xgboost_oof_and_test(
        train_df,
        test_df,
        sensors,
        n_regimes,
        rul_params,
        seed=seed,
        alpha=alpha,
        healthy_cycle_limit=healthy_cycle_limit,
        n_jobs=n_jobs,
    )
    y_cal = bundle["tr_meta"]["RUL"].to_numpy(dtype=float)
    y_true = bundle["te_meta"]["RUL"].to_numpy(dtype=float)
    pred = bundle["pred_point"]

    if conformal_method == "cqr":
        q_corr = fit_cqr_from_quantiles(y_cal, bundle["oof_q_lo"], bundle["oof_q_hi"], alpha=alpha)
        lower, upper = apply_cqr_interval(bundle["pred_q_lo"], bundle["pred_q_hi"], q_corr, rul_cap=DEFAULT_RUL_CAP)
    else:
        conformal = ConformalRULInterval(alpha=alpha, n_bins=3, rul_cap=DEFAULT_RUL_CAP).fit(y_cal, bundle["oof_point"])
        lower, upper = conformal.predict_interval(pred)

    timeline_in = pd.DataFrame({
        "unit_id": bundle["te_meta"]["unit_id"].to_numpy(),
        "cycle": bundle["te_meta"]["cycle"].to_numpy(),
        "RUL_true": y_true,
        "RUL_pred": pred,
        "RUL_lower": lower,
        "RUL_upper": upper,
    })
    metrics = interval_metrics(y_true, lower, upper)
    inside = (y_true >= lower) & (y_true <= upper)
    per_engine_cov = pd.Series(inside).groupby(timeline_in["unit_id"]).mean()
    rul_metrics = {
        "RMSE": float(np.sqrt(np.mean((y_true - pred) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - pred))),
    }
    unc = {
        "Subset": subset_key,
        "Seed": seed,
        "Model": "XGBoost (tuned)",
        "Conformal_method": conformal_method,
        "Hysteresis_band": float(hysteresis_band),
        "Nominal_coverage": 1.0 - alpha,
        **metrics,
        **rul_metrics,
        "Per_engine_coverage_p10": float(per_engine_cov.quantile(0.10)),
        "Per_engine_coverage_median": float(per_engine_cov.median()),
        "Calibration_rows": int(len(y_cal)),
        "Test_engines": int(len(test_units)),
    }

    # SPC: T50 chart and 13-sensor MEWMA
    regimes = RegimeDecoupler(n_clusters=n_regimes, random_state=seed).fit(train_df)
    alarms, trace, spc = compute_fleet_alarms(train_df, test_df, subset_key, seed, healthy_cycle_limit)
    mv = MultivariateResidualMonitor(
        healthy_cycle_limit=healthy_cycle_limit, random_state=seed, calibration=mewma_calibration
    ).fit(regimes.transform(train_df))
    mv_alarms, _, mv_summary = mv.alarms(mv.score(regimes.transform(test_df)))
    extra = {"anomaly_mv": mv_alarms}

    def _build_tl(pol: CriticalityPolicy) -> pd.DataFrame:
        if hysteresis_band > 0.0:
            return apply_hysteresis_to_timeline(timeline_in, pol, alarms, extra, band=hysteresis_band)
        return build_alert_timeline(timeline_in, pol, alarms, extra)

    # Criticality strategies, threshold sensitivity and cost
    timeline = _build_tl(policy)
    comparison = evaluate_strategies(timeline, policy)
    stability = pd.DataFrame([{"Strategy": s, **flicker_metrics(timeline, s)} for s in comparison["Strategy"]])
    comparison = comparison.merge(stability, on="Strategy", how="left")

    sens, costs, timelines = [], [], []
    for name, pol in _policy_grid(policy).items():
        tl = _build_tl(pol)
        sens.append(evaluate_strategies(tl, pol).assign(Policy=name))
        costs.append(cost_table(tl).assign(Policy=name))
        keep = [
            "unit_id", "cycle", "RUL_true", "RUL_pred", "RUL_lower", "RUL_upper",
            *[c for c in tl.columns if c.startswith("level_")],
        ]
        timelines.append(tl[keep].assign(Policy=name))

    return {
        "timeline": timeline,
        "uncertainty": unc,
        "strategies": comparison,
        "sensitivity": pd.concat(sens, ignore_index=True),
        "events": generate_alert_events(timeline, "interval"),
        "alarms": alarms,
        "trace": trace,
        "spc_summary": spc,
        "test_units": [int(u) for u in test_units],
        "policy": policy,
        "spc_mv_summary": mv_summary,
        "mv_alarms": mv_alarms,
        "costs": pd.concat(costs, ignore_index=True),
        "timelines": pd.concat(timelines, ignore_index=True),
    }


def _write_alert_messages(
    events: pd.DataFrame,
    timeline: pd.DataFrame,
    policy: CriticalityPolicy,
    table_dir: Path,
    alpha: float,
    seed: int,
    max_report_events: int,
) -> None:
    """Alert messages (facts -> deterministic text, using the lower-bound interval strategy)."""
    warn_events = events.loc[events["to_level"].isin([LEVEL_NAMES[WARNING], LEVEL_NAMES[CRITICAL]])]
    if len(warn_events) > max_report_events:
        warn_events = warn_events.sample(max_report_events, random_state=seed)
    messages = []
    for ev in warn_events.to_dict("records"):
        history = timeline.loc[(timeline["unit_id"] == ev["unit_id"]) & (timeline["cycle"] <= ev["cycle"])]
        facts = build_facts(history, policy, strategy="interval", coverage_pct=100 * (1 - alpha))
        messages.append((ev, facts, render_report(facts)))
    if messages:
        pd.DataFrame([{**f, "message": m} for _, f, m in messages]).drop(columns=["thresholds"]).to_csv(
            table_dir / "alert_messages.csv", index=False
        )
        (table_dir / "example_alert_messages.md").write_text(
            "# Example alert messages\n\n" + "\n\n".join(f"- {m}" for _, _, m in messages[:3]) + "\n",
            encoding="utf-8",
        )


def run_monitoring_layer(
    subset: str,
    output_dir: Path,
    seed: int = DEFAULT_RANDOM_STATE,
    healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
    alpha: float = CONFORMAL_ALPHA,
    policy: CriticalityPolicy | None = None,
    sample_engine_id: int | None = 179,
    max_report_events: int = 60,
    loader: CMapssLoader | None = None,
    figure_renderer=None,
    conformal_method: str = "cqr",
    hysteresis_band: float = HYSTERESIS_BAND,
) -> dict[str, pd.DataFrame]:
    """Computes the layer and writes tables, reports and figures."""
    table_dir, figure_dir = Path(output_dir) / "tables", Path(output_dir) / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[monitoring] Tuned XGBoost + {conformal_method.upper()} + hysteresis({hysteresis_band:g}) for {subset} (alpha={alpha})",
        flush=True,
    )
    res = compute_monitoring(
        subset,
        seed=seed,
        healthy_cycle_limit=healthy_cycle_limit,
        alpha=alpha,
        policy=policy,
        loader=loader,
        conformal_method=conformal_method,
        hysteresis_band=hysteresis_band,
    )
    policy, timeline = res["policy"], res["timeline"]

    unc = pd.DataFrame([res["uncertainty"]])
    unc.to_csv(table_dir / "rul_uncertainty_metrics.csv", index=False)
    pd.DataFrame([res["spc_summary"]]).to_csv(table_dir / "spc_detection_summary_t50.csv", index=False)
    pd.DataFrame([res["spc_mv_summary"]]).to_csv(table_dir / "spc_detection_summary_mewma.csv", index=False)
    timeline.to_csv(table_dir / "alert_timeline.csv", index=False)
    res["strategies"].to_csv(table_dir / "criticality_strategy_comparison.csv", index=False)
    res["sensitivity"].to_csv(table_dir / "criticality_policy_sensitivity.csv", index=False)
    res["costs"].to_csv(table_dir / "maintenance_costs.csv", index=False)
    events = res["events"]
    events.to_csv(table_dir / "alert_events.csv", index=False)

    u = res["uncertainty"]
    print(
        f"  -> RMSE {u['RMSE']:.2f} | coverage {u['coverage']:.3f} (nominal {1 - alpha:.2f}) | "
        f"critical-zone {u['coverage_critical_zone']:.3f} | width {u['mean_width']:.1f}",
        flush=True,
    )
    print(
        res["strategies"][
            ["Strategy", "Missed_critical_rate", "False_alarm_rate_normal", "Median_warning_lead_time"]
        ].round(3).to_string(index=False),
        flush=True,
    )

    _write_alert_messages(events, timeline, policy, table_dir, alpha, seed, max_report_events)

    # Figures (through a callback, so monitoring/ does not depend on reporting/)
    if figure_renderer is not None:
        figure_renderer(res, figure_dir, table_dir, sample_engine_id, healthy_cycle_limit, alpha)
    return {"uncertainty": unc, "strategies": res["strategies"], "sensitivity": res["sensitivity"], "events": events}


def compute_regime_variance(subsets, seeds, loader: CMapssLoader | None = None) -> pd.DataFrame:
    """Share of T50 variance explained by the regime (test engines)."""
    loader = loader or CMapssLoader()
    rows = []
    for subset in subsets:
        frame = loader.load(subset)
        k = _n_regimes(subset)
        for seed in seeds:
            train_units, test_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=seed)
            train_df, test_df = frame.loc[frame["unit_id"].isin(train_units)], frame.loc[frame["unit_id"].isin(test_units)]
            decoupler = RegimeDecoupler(n_clusters=k, random_state=seed).fit(train_df)
            v = RegimeDecoupler.variance_decomposition(decoupler.transform(test_df), "T50", reference_frame=decoupler.transform(train_df))
            rows.append({
                "Subset": subset,
                "Seed": seed,
                "Regimes": k,
                "Between_regime_pct": v["pct_between_regime"],
                "Within_regime_pct": v["pct_within_regime"],
                "OOS_R2_regime_mean": v["oos_r2"],
            })
    return pd.DataFrame(rows)


def run_regime_variance(subsets, seeds, output_dir: Path, *, plot_fn=None) -> pd.DataFrame:
    out = Path(output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    table = compute_regime_variance(subsets, seeds)
    table.to_csv(out / "tables" / "regime_variance_by_subset_raw.csv", index=False)
    summary = table.groupby(["Subset", "Regimes"], as_index=False).agg(
        Between_regime_pct_mean=("Between_regime_pct", "mean"),
        Between_regime_pct_std=("Between_regime_pct", "std"),
        OOS_R2_mean=("OOS_R2_regime_mean", "mean"),
        Runs=("Seed", "size"),
    )
    summary.to_csv(out / "tables" / "regime_variance_by_subset.csv", index=False)
    if plot_fn is not None:
        plot_fn(table, out / "figures" / "fig_regime_variance_by_subset.png")
    return summary


RUN_PARTS = ("uncertainty", "spc", "spc_mv", "sensitivity", "costs")


def _run_dir(out: Path, subset: str, seed: int) -> Path:
    return out / "runs" / f"{subset}_seed{seed}"


def run_one(
    subset: str,
    seed: int,
    out: Path,
    alpha: float,
    healthy_cycle_limit: int,
    mewma_calibration: str = MEWMA_CALIBRATION_MONITORING,
) -> None:
    """Computes and writes one (subset, seed) right away (a crash keeps what finished)."""
    d = _run_dir(out, subset, seed)
    if all((d / f"{part}.csv").exists() for part in RUN_PARTS):
        print(f"[repeat] {subset} seed={seed} already done, skipping", flush=True)
        return
    print(f"[repeat] {subset} seed={seed}", flush=True)
    res = compute_monitoring(subset, seed, healthy_cycle_limit, alpha, mewma_calibration=mewma_calibration)
    d.mkdir(parents=True, exist_ok=True)
    tag = {"Subset": subset, "Seed": seed}
    tables = {
        "uncertainty": pd.DataFrame([res["uncertainty"]]),
        "spc": pd.DataFrame([{**tag, **res["spc_summary"]}]),
        "spc_mv": pd.DataFrame([{**tag, **res["spc_mv_summary"]}]),
        "sensitivity": res["sensitivity"].assign(**tag),
        "costs": res["costs"].assign(**tag),
    }
    res["timelines"].assign(**tag).to_csv(d / "timelines.csv.gz", index=False)
    for part in reversed(RUN_PARTS):  # "uncertainty" written last marks the run as complete
        tables[part].to_csv(d / f"{part}.csv", index=False)
    print(f"[repeat] {subset} seed={seed} saved", flush=True)


def _mean_std(df, keys, cols):
    agg = df.groupby(keys)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg["Runs"] = df.groupby(keys).size()
    return agg.reset_index()


def aggregate_repeated(out: Path, *, plot_fn=None) -> pd.DataFrame:
    """Reads every finished run and writes the tables and the figure."""
    out = Path(out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    loaded = {part: [] for part in RUN_PARTS}
    for d in sorted((out / "runs").glob("*_seed*")):
        if all((d / f"{part}.csv").exists() for part in RUN_PARTS):
            for part in RUN_PARTS:
                loaded[part].append(pd.read_csv(d / f"{part}.csv"))
    frames = {part: pd.concat(v, ignore_index=True) for part, v in loaded.items() if v}
    unc, strat, spc = frames["uncertainty"], frames["sensitivity"], frames["spc"]
    unc.to_csv(out / "tables" / "monitoring_repeated_uncertainty_raw.csv", index=False)
    strat.to_csv(out / "tables" / "monitoring_repeated_strategies_raw.csv", index=False)
    spc.to_csv(out / "tables" / "monitoring_repeated_spc_raw.csv", index=False)
    unc_cols = ["coverage", "coverage_critical_zone", "mean_width", "Per_engine_coverage_p10", "RMSE", "MAE"]
    _mean_std(unc, ["Subset"], unc_cols).to_csv(out / "tables" / "monitoring_repeated_uncertainty_summary.csv", index=False)
    strat_cols = [
        "Alert_precision", "Alert_recall", "Alert_F1", "Missed_critical_rate",
        "False_alarm_rate_normal", "Within_one_level", "Median_warning_lead_time",
        "Engines_never_alerted", "Engines_premature_alert",
    ]
    strat_summary = _mean_std(strat, ["Subset", "Policy", "Strategy"], strat_cols)
    strat_summary.to_csv(out / "tables" / "monitoring_repeated_summary.csv", index=False)
    spc_cols = ["detection_rate_pct", "mean_lead_time_cycles", "mean_healthy_false_alarm_pct", "premature_alarm_pct"]
    _mean_std(spc, ["Subset"], spc_cols).to_csv(out / "tables" / "monitoring_repeated_spc_summary.csv", index=False)
    if "spc_mv" in frames:
        frames["spc_mv"].to_csv(out / "tables" / "monitoring_repeated_spc_mv_raw.csv", index=False)
        _mean_std(frames["spc_mv"], ["Subset"], spc_cols).to_csv(out / "tables" / "monitoring_repeated_spc_mv_summary.csv", index=False)
    if "costs" in frames:
        c = frames["costs"]
        c.to_csv(out / "tables" / "monitoring_repeated_costs_raw.csv", index=False)
        _mean_std(
            c, ["Subset", "Policy", "Strategy", "Cost_ratio", "Lead"],
            ["Relative_to_oracle", "Failures", "Mean_unused_cycles"],
        ).to_csv(out / "tables" / "monitoring_repeated_costs_summary.csv", index=False)
    if plot_fn is not None:
        plot_fn(strat, out / "figures" / "fig_criticality_tradeoff_repeated.png")
    return strat_summary


def run_repeated_experiments(
    subsets,
    seeds,
    output_dir: Path,
    alpha: float = CONFORMAL_ALPHA,
    healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
    jobs: int = 1,
    mewma_calibration: str = MEWMA_CALIBRATION_MONITORING,
    *,
    plot_fn=None,
) -> pd.DataFrame:
    """Repeats the layer over subsets x seeds and reports mean ± std."""
    out = Path(output_dir)
    jobs_list = [(subset, seed) for subset in subsets for seed in seeds]
    if jobs > 1:
        from joblib import Parallel, delayed
        Parallel(n_jobs=jobs)(delayed(run_one)(subset, seed, out, alpha, healthy_cycle_limit, mewma_calibration) for subset, seed in jobs_list)
    else:
        for subset, seed in jobs_list:
            run_one(subset, seed, out, alpha, healthy_cycle_limit, mewma_calibration)
    return aggregate_repeated(out, plot_fn=plot_fn)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Repeat the monitoring layer over subsets and seeds (mean +- std).")
    parser.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument("--jobs", type=int, default=3, help="parallel (subset, seed) runs")
    parser.add_argument("--regime-variance-only", action="store_true", help="only the T50 regime-variance table and figure (fast)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR / "monitoring_repeated")
    parser.add_argument(
        "--mewma-calibration",
        choices=("empirical", "synthetic"),
        default=MEWMA_CALIBRATION_MONITORING,
        help="MEWMA T² limit (protocol default for monitoring: synthetic; empirical reproduces the earlier run)",
    )
    parser.add_argument("--aggregate-only", action="store_true", help="rebuild the summary tables from finished runs")
    args = parser.parse_args(argv)
    if args.aggregate_only:
        print(aggregate_repeated(args.output_dir).round(3).to_string(index=False))
        return 0
    if args.regime_variance_only:
        print(run_regime_variance(args.subsets, args.seeds, args.output_dir).round(3).to_string(index=False))
        return 0
    summary = run_repeated_experiments(args.subsets, args.seeds, args.output_dir, jobs=args.jobs, mewma_calibration=args.mewma_calibration)
    print(summary.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
