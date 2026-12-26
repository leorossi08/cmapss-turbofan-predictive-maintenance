"""Exp. A: intervalos conformais (Mondrian e CQR) e histerese nos modelos de RUL ajustados (FD004)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from pdm_cmapss.data.features import CausalFeatureEngineer
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.data.splits import split_engine_units
from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor
from pdm_cmapss.detection.regime import RegimeDecoupler
from pdm_cmapss.domain.rul import compute_piecewise_rul
from pdm_cmapss.domain.schema import (
    DEFAULT_HEALTHY_CYCLE_LIMIT,
    DEFAULT_RUL_CAP,
    SETTING_COLUMNS,
)
from pdm_cmapss.experiments.rul.hyperparameters import montar_dados, montar_modelo
from pdm_cmapss.modeling.registry import get_model_pool, grouped_oof
from pdm_cmapss.monitoring.alerts import (
    CRITICAL,
    CriticalityPolicy,
    build_alert_timeline,
    cost_table,
    debounce,
    evaluate_strategies,
    strategy_names,
)
from pdm_cmapss.monitoring.layer import MEWMA_CALIBRATION_MONITORING, _policy_grid, compute_fleet_alarms
from pdm_cmapss.monitoring.uncertainty import ConformalRULInterval, interval_metrics
from pdm_cmapss.pipeline.extra_models import fit_predict
from pdm_cmapss.protocol import CONFORMAL_ALPHA, TEST_RATIO

def fit_cqr_from_quantiles(
    y_cal: np.ndarray,
    q_lo_cal: np.ndarray,
    q_hi_cal: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Correção conformal Q_{1-alpha} do CQR (Romano et al., 2019)."""
    y = np.asarray(y_cal, dtype=float)
    lo = np.minimum(np.asarray(q_lo_cal, dtype=float), np.asarray(q_hi_cal, dtype=float))
    hi = np.maximum(np.asarray(q_lo_cal, dtype=float), np.asarray(q_hi_cal, dtype=float))
    if y.shape != lo.shape or y.shape != hi.shape or y.size < 20:
        raise ValueError("need matching calibration arrays with >= 20 points for CQR")
    scores = np.maximum(lo - y, y - hi)
    n = y.size
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, level, method="higher"))


def apply_cqr_interval(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    correction: float,
    rul_cap: float = DEFAULT_RUL_CAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo CQR sem cruzamento, cortado em [0, teto da RUL]."""
    lo_raw = np.minimum(np.asarray(q_lo, dtype=float), np.asarray(q_hi, dtype=float))
    hi_raw = np.maximum(np.asarray(q_lo, dtype=float), np.asarray(q_hi, dtype=float))
    lo = np.clip(lo_raw - correction, 0.0, rul_cap)
    hi = np.clip(hi_raw + correction, 0.0, rul_cap)
    return np.minimum(lo, hi), np.maximum(lo, hi)


def levels_with_hysteresis(
    rul: np.ndarray,
    policy: CriticalityPolicy,
    band: float = 5.0,
) -> np.ndarray:
    """Níveis de criticidade com histerese na descida (tipo Schmitt trigger)."""
    r = np.asarray(rul, dtype=float)
    raw = policy.level_from_rul(r)
    thresh = (np.inf, float(policy.attention), float(policy.warning), float(policy.critical))
    out = np.empty(len(raw), dtype=int)
    if len(raw) == 0:
        return out
    cur = int(raw[0])
    for t in range(len(raw)):
        cand = int(raw[t])
        if cand > cur:
            cur = cand
        else:
            while cur > 0 and r[t] > thresh[cur] + band:
                cur -= 1
        out[t] = cur
    return out


def apply_hysteresis_to_timeline(
    frame: pd.DataFrame,
    policy: CriticalityPolicy,
    first_alarm_cycle: dict[int, int | None],
    extra_alarms: dict[str, dict[int, int | None]],
    band: float = 5.0,
) -> pd.DataFrame:
    """Linha do tempo de criticidade com histerese na descida."""
    parts = []
    for unit_id, eng in frame.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=False):
        eng = eng.copy()
        eng["anomaly_active"] = (
            eng["cycle"] >= first_alarm_cycle[int(unit_id)]
            if first_alarm_cycle.get(int(unit_id)) is not None
            else pd.Series(False, index=eng.index)
        )
        eng["level_true"] = policy.level_from_rul(eng["RUL_true"])
        raw_point = policy.level_from_rul(eng["RUL_pred"])
        raw_int = levels_with_hysteresis(eng["RUL_lower"].to_numpy(), policy, band=band)
        raw = {
            "point": raw_point,
            "interval": raw_int,
            "interval+anomaly": np.minimum(raw_int + eng["anomaly_active"].to_numpy(dtype=int) * (raw_int > 0), CRITICAL),
        }
        for name, alarm_map in extra_alarms.items():
            ac = alarm_map.get(int(unit_id))
            active = eng["cycle"] >= ac if ac is not None else pd.Series(False, index=eng.index)
            eng[f"{name}_active"] = active
            raw[f"interval+{name}"] = np.minimum(raw_int + np.asarray(active, dtype=int) * (raw_int > 0), CRITICAL)
        for name, lvls in raw.items():
            eng[f"level_{name}"] = debounce(lvls, policy.persistence)
        parts.append(eng)
    return pd.concat(parts, ignore_index=True)


def flicker_metrics(timeline: pd.DataFrame, strategy: str) -> dict[str, float]:
    """Por motor: trocas de nível, reversões e saltos do intervalo."""
    col = f"level_{strategy}"
    transitions, reversals, jumps = [], [], []
    for _, eng in timeline.groupby("unit_id", sort=False):
        eng = eng.sort_values("cycle")
        lvl = eng[col].to_numpy(dtype=int)
        lo = eng["RUL_lower"].to_numpy(dtype=float)
        pred = eng["RUL_pred"].to_numpy(dtype=float)
        if len(lvl) > 1:
            dl = np.diff(lvl)
            transitions.append(int((dl != 0).sum()))
            reversals.append(int((dl < 0).sum()))
            jumps.append(int(((np.abs(np.diff(lo)) >= 15.0) & (np.abs(np.diff(pred)) <= 5.0)).sum()))
        else:
            transitions.append(0)
            reversals.append(0)
            jumps.append(0)
    return {
        "Transitions_per_engine": float(np.mean(transitions)),
        "Reversals_per_engine": float(np.mean(reversals)),
        "Lower_jumps_ge15_per_engine": float(np.mean(jumps)),
    }


def _make_quantile_estimator(model_name: str, q: float, params: dict, seed: int, n_jobs: int):
    h = dict(params.get("hyper", {}))
    if model_name == "LightGBM (ref.)":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=80, max_depth=6,
            learning_rate=0.08, random_state=seed, n_jobs=n_jobs, verbose=-1,
        )
    if model_name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=q, tree_method="hist",
            n_estimators=h.get("n_estimators", 300), max_depth=h.get("max_depth", 6),
            learning_rate=h.get("learning_rate", 0.05), subsample=h.get("subsample", 0.8),
            colsample_bytree=h.get("colsample_bytree", 0.8), min_child_weight=h.get("min_child_weight", 3),
            reg_lambda=h.get("reg_lambda", 1.0), random_state=seed, n_jobs=n_jobs,
        )
    if model_name == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            loss_function=f"Quantile:alpha={q}",
            iterations=h.get("iterations", 400), depth=h.get("depth", 5),
            learning_rate=h.get("learning_rate", 0.08), l2_leaf_reg=h.get("l2_leaf_reg", 5.0),
            random_seed=seed, thread_count=n_jobs, verbose=0,
        )
    raise ValueError(f"Unsupported quantile estimator for {model_name!r}")


def _oof_and_test_predictions(
    model_label: str,
    model_key: str | None,
    params: dict | None,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sensors: list[str],
    seed: int,
    n_jobs: int,
) -> dict:
    """OOF de 5 folds por motor + previsão no teste (ponto e quantis 0,05/0,95)."""
    if model_label == "LightGBM (ref.)":
        engineer = CausalFeatureEngineer(sensors, windows=(5, 10)).fit(train_df, DEFAULT_HEALTHY_CYCLE_LIMIT)
        tr_fe = engineer.transform(train_df)
        te_fe = engineer.transform(test_df)
        base_features = [*sensors, *SETTING_COLUMNS, "cycle"]
        features = [*base_features, *[c for c in tr_fe.columns if c not in train_df.columns]]
        est_point = clone(get_model_pool(seed)["LightGBM"])
        if hasattr(est_point, "set_params"):
            est_point.set_params(n_jobs=n_jobs)
        _, oof_point = grouped_oof(tr_fe, features, estimator=est_point, n_splits=5, random_state=seed)
        _, oof_q05 = grouped_oof(tr_fe, features, estimator=_make_quantile_estimator("LightGBM (ref.)", 0.05, {}, seed, n_jobs), n_splits=5, random_state=seed)
        _, oof_q95 = grouped_oof(tr_fe, features, estimator=_make_quantile_estimator("LightGBM (ref.)", 0.95, {}, seed, n_jobs), n_splits=5, random_state=seed)

        X_tr, y_tr = tr_fe[features].to_numpy(dtype=float), tr_fe["RUL"].to_numpy(dtype=float)
        X_te = te_fe[features].to_numpy(dtype=float)
        pred_point = clone(est_point).fit(X_tr, y_tr).predict(X_te)
        pred_q05 = _make_quantile_estimator("LightGBM (ref.)", 0.05, {}, seed, n_jobs).fit(X_tr, y_tr).predict(X_te)
        pred_q95 = _make_quantile_estimator("LightGBM (ref.)", 0.95, {}, seed, n_jobs).fit(X_tr, y_tr).predict(X_te)
        return {
            "tr_meta": tr_fe[["unit_id", "cycle", "RUL"]].reset_index(drop=True),
            "te_meta": te_fe[["unit_id", "cycle", "RUL"]].reset_index(drop=True),
            "oof_point": np.clip(oof_point, 0.0, DEFAULT_RUL_CAP),
            "oof_q05": np.clip(oof_q05, 0.0, DEFAULT_RUL_CAP),
            "oof_q95": np.clip(oof_q95, 0.0, DEFAULT_RUL_CAP),
            "pred_point": np.clip(pred_point, 0.0, DEFAULT_RUL_CAP),
            "pred_q05": np.clip(pred_q05, 0.0, DEFAULT_RUL_CAP),
            "pred_q95": np.clip(pred_q95, 0.0, DEFAULT_RUL_CAP),
        }

    assert params is not None and model_key is not None
    oof_parts = []
    splitter = GroupKFold(n_splits=5)
    for tr_idx, va_idx in splitter.split(train_df, groups=train_df["unit_id"]):
        tr_fold = train_df.iloc[tr_idx].reset_index(drop=True)
        va_fold = train_df.iloc[va_idx].reset_index(drop=True)
        tr_f, va_f, cols_f = montar_dados(tr_fold, va_fold, sensors, 6, params)
        kind, est = montar_modelo(model_key, params, seed, device="cpu", n_jobs=n_jobs)
        pred_f = fit_predict(kind, est, tr_f, cols_f, va_f)

        X_f, y_f = tr_f[cols_f].to_numpy(dtype=float), tr_f["RUL"].to_numpy(dtype=float)
        Xv_f = va_f[cols_f].to_numpy(dtype=float)
        q05_f = _make_quantile_estimator(model_key, 0.05, params, seed, n_jobs).fit(X_f, y_f).predict(Xv_f)
        q95_f = _make_quantile_estimator(model_key, 0.95, params, seed, n_jobs).fit(X_f, y_f).predict(Xv_f)
        part = va_f[["unit_id", "cycle", "RUL"]].copy()
        part["oof_point"] = np.clip(pred_f, 0.0, DEFAULT_RUL_CAP)
        part["oof_q05"] = np.clip(q05_f, 0.0, DEFAULT_RUL_CAP)
        part["oof_q95"] = np.clip(q95_f, 0.0, DEFAULT_RUL_CAP)
        oof_parts.append(part)

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    tr_full, te_full, cols = montar_dados(train_df, test_df, sensors, 6, params)
    assert (oof_df["unit_id"].to_numpy() == tr_full["unit_id"].to_numpy()).all()
    assert (oof_df["cycle"].to_numpy() == tr_full["cycle"].to_numpy()).all()

    kind, est_full = montar_modelo(model_key, params, seed, device="cpu", n_jobs=n_jobs)
    pred_point = fit_predict(kind, est_full, tr_full, cols, te_full)
    X_tr, y_tr = tr_full[cols].to_numpy(dtype=float), tr_full["RUL"].to_numpy(dtype=float)
    X_te = te_full[cols].to_numpy(dtype=float)
    pred_q05 = _make_quantile_estimator(model_key, 0.05, params, seed, n_jobs).fit(X_tr, y_tr).predict(X_te)
    pred_q95 = _make_quantile_estimator(model_key, 0.95, params, seed, n_jobs).fit(X_tr, y_tr).predict(X_te)
    return {
        "tr_meta": oof_df[["unit_id", "cycle", "RUL"]].reset_index(drop=True),
        "te_meta": te_full[["unit_id", "cycle", "RUL"]].reset_index(drop=True),
        "oof_point": oof_df["oof_point"].to_numpy(dtype=float),
        "oof_q05": oof_df["oof_q05"].to_numpy(dtype=float),
        "oof_q95": oof_df["oof_q95"].to_numpy(dtype=float),
        "pred_point": np.clip(pred_point, 0.0, DEFAULT_RUL_CAP),
        "pred_q05": np.clip(pred_q05, 0.0, DEFAULT_RUL_CAP),
        "pred_q95": np.clip(pred_q95, 0.0, DEFAULT_RUL_CAP),
    }


def run_exp_a(seeds: list[int], out: Path, tables: Path, params_dir: Path, n_jobs: int) -> None:
    print("\n=== Exp. A: Modelo ajustado + CQR + histerese no monitoramento (FD004) ===", flush=True)
    loader = CMapssLoader()
    frame = loader.load("FD004")
    frame["RUL"] = compute_piecewise_rul(frame)
    params_xgb = json.loads((params_dir / "FD004" / "XGBoost" / "melhores.json").read_text())["params"]
    params_cb = json.loads((params_dir / "FD004" / "CatBoost" / "melhores.json").read_text())["params"]
    specs = (
        ("LightGBM (ref.)", None, None),
        ("XGBoost (ajustado)", "XGBoost", params_xgb),
        ("CatBoost (ajustado)", "CatBoost", params_cb),
    )
    base_policy = CriticalityPolicy()
    policies = _policy_grid(base_policy)

    summary_rows, cost_rows, traj_parts = [], [], []
    for seed in seeds:
        t0 = time.perf_counter()
        train_units, test_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=seed)
        train_df = frame.loc[frame["unit_id"].isin(train_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        test_df = frame.loc[frame["unit_id"].isin(test_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        sensors = loader.informative_sensors(train_df)

        regimes = RegimeDecoupler(n_clusters=6, random_state=seed).fit(train_df)
        alarms, _, _ = compute_fleet_alarms(train_df, test_df, "FD004", seed, DEFAULT_HEALTHY_CYCLE_LIMIT)
        mv = MultivariateResidualMonitor(
            healthy_cycle_limit=DEFAULT_HEALTHY_CYCLE_LIMIT, random_state=seed, calibration=MEWMA_CALIBRATION_MONITORING,
        ).fit(regimes.transform(train_df))
        mv_alarms, _, _ = mv.alarms(mv.score(regimes.transform(test_df)))
        extra_alarms = {"anomaly_mv": mv_alarms}

        for model_label, model_key, params in specs:
            bundle = _oof_and_test_predictions(model_label, model_key, params, train_df, test_df, sensors, seed, n_jobs)
            y_cal = bundle["tr_meta"]["RUL"].to_numpy(dtype=float)
            y_true = bundle["te_meta"]["RUL"].to_numpy(dtype=float)
            pred = bundle["pred_point"]

            mon = ConformalRULInterval(alpha=CONFORMAL_ALPHA, n_bins=3).fit(y_cal, bundle["oof_point"])
            lo_mon, hi_mon = mon.predict_interval(pred)

            q_corr = fit_cqr_from_quantiles(y_cal, bundle["oof_q05"], bundle["oof_q95"], alpha=CONFORMAL_ALPHA)
            lo_cqr, hi_cqr = apply_cqr_interval(bundle["pred_q05"], bundle["pred_q95"], q_corr)

            variants = (
                ("Mondrian 3 tercis", lo_mon, hi_mon, False),
                ("Mondrian + histerese", lo_mon, hi_mon, True),
                ("CQR contínuo", lo_cqr, hi_cqr, False),
                ("CQR + histerese", lo_cqr, hi_cqr, True),
            )
            rmse = float(np.sqrt(np.mean((y_true - pred) ** 2)))
            mae = float(np.mean(np.abs(y_true - pred)))

            for method_name, lo, hi, use_hyst in variants:
                tl_in = pd.DataFrame({
                    "unit_id": bundle["te_meta"]["unit_id"].to_numpy(),
                    "cycle": bundle["te_meta"]["cycle"].to_numpy(),
                    "RUL_true": y_true, "RUL_pred": pred, "RUL_lower": lo, "RUL_upper": hi,
                })
                im = interval_metrics(y_true, lo, hi, critical_threshold=50.0)
                inside = (y_true >= lo) & (y_true <= hi)
                p10 = float(pd.Series(inside).groupby(tl_in["unit_id"]).mean().quantile(0.10))

                for pol_name, pol in policies.items():
                    tl = (
                        apply_hysteresis_to_timeline(tl_in, pol, alarms, extra_alarms, band=5.0)
                        if use_hyst
                        else build_alert_timeline(tl_in, pol, alarms, extra_alarms)
                    )
                    ct = cost_table(tl, trigger=CRITICAL).assign(
                        Subset="FD004", Seed=seed, Model=model_label, Conformal_method=method_name, Policy=pol_name,
                    )
                    cost_rows.append(ct)
                    if pol_name == "critical<=15":
                        ev_strat = evaluate_strategies(tl, pol).set_index("Strategy")
                        for strat in strategy_names(tl):
                            fm = flicker_metrics(tl, strat)
                            sr = ev_strat.loc[strat]
                            summary_rows.append({
                                "Subset": "FD004", "Seed": seed, "Model": model_label,
                                "Conformal_method": method_name, "Strategy": strat,
                                **im, "Per_engine_coverage_p10": p10, "RMSE": rmse, "MAE": mae,
                                "Alert_F1": float(sr["Alert_F1"]),
                                "Missed_critical_rate": float(sr["Missed_critical_rate"]),
                                "False_alarm_rate_normal": float(sr["False_alarm_rate_normal"]),
                                "Median_warning_lead_time": float(sr["Median_warning_lead_time"]),
                                **fm,
                            })
                        if seed == 42 and method_name in {"Mondrian 3 tercis", "CQR contínuo", "CQR + histerese"}:
                            traj_parts.append(
                                tl[["unit_id", "cycle", "RUL_true", "RUL_pred", "RUL_lower", "RUL_upper",
                                    "level_point", "level_interval", "level_interval+anomaly", "level_interval+anomaly_mv"]]
                                .assign(Model=model_label, Conformal_method=method_name)
                            )
        print(f"[Exp. A] seed={seed} concluída em {time.perf_counter() - t0:.1f} s", flush=True)

    raw_res = pd.DataFrame(summary_rows)
    raw_cost = pd.concat(cost_rows, ignore_index=True)
    exp_dir = out / "exp_a"
    exp_dir.mkdir(parents=True, exist_ok=True)
    raw_res.to_csv(exp_dir / "resumo_por_semente.csv", index=False)
    raw_cost.to_csv(exp_dir / "custos_por_semente.csv", index=False)
    if traj_parts:
        pd.concat(traj_parts, ignore_index=True).to_csv(out / "exp_a_trajetorias_seed42.csv", index=False)

    num_cols = [
        "coverage", "coverage_critical_zone", "mean_width", "mean_width_critical_zone",
        "Per_engine_coverage_p10", "RMSE", "MAE", "Alert_F1", "Missed_critical_rate",
        "False_alarm_rate_normal", "Median_warning_lead_time",
        "Transitions_per_engine", "Reversals_per_engine", "Lower_jumps_ge15_per_engine",
    ]
    g_res = raw_res.groupby(["Subset", "Model", "Conformal_method", "Strategy"])[num_cols]
    summ_res = g_res.mean().add_suffix("_mean").join(g_res.std().add_suffix("_std")).reset_index()
    summ_res["Runs"] = g_res.size().to_numpy()

    g_cost = raw_cost.groupby(["Subset", "Model", "Conformal_method", "Policy", "Strategy", "Cost_ratio", "Lead"])[
        ["Relative_to_oracle", "Failures", "Mean_unused_cycles"]
    ]
    summ_cost = g_cost.mean().add_suffix("_mean").join(g_cost.std().add_suffix("_std")).reset_index()
    summ_cost["Runs"] = g_cost.size().to_numpy()

    tables.mkdir(parents=True, exist_ok=True)
    summ_res.to_csv(tables / "conformal_modelo_ajustado_resumo.csv", index=False)
    summ_cost.to_csv(tables / "conformal_modelo_ajustado_custos.csv", index=False)

    ref_row = summ_res[
        (summ_res["Model"] == "LightGBM (ref.)")
        & (summ_res["Conformal_method"] == "Mondrian 3 tercis")
        & (summ_res["Strategy"] == "interval")
    ].iloc[0]
    ref_csv = tables / "monitoring_repeated_uncertainty_summary.csv"
    if ref_csv.exists():
        old_fd4 = pd.read_csv(ref_csv).query("Subset == 'FD004'").iloc[0]
        diff = abs(ref_row["RMSE_mean"] - old_fd4["RMSE_mean"])
        print(f"[Exp. A] conferência LightGBM ref FD004 RMSE={ref_row['RMSE_mean']:.4f} vs versionado={old_fd4['RMSE_mean']:.4f} (Δ={diff:.5f})", flush=True)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summ_res[summ_res["Strategy"] == "interval"][[
            "Model", "Conformal_method", "RMSE_mean", "coverage_critical_zone_mean",
            "mean_width_critical_zone_mean", "Transitions_per_engine_mean", "Reversals_per_engine_mean",
            "Lower_jumps_ge15_per_engine_mean",
        ]].round(3).to_string(index=False), flush=True)

