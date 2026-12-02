"""Detalhes da metodologia (Capítulo 4) que a monografia afirma e que nenhum outro teste conferia, com dados sintéticos pequenos."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from pdm_cmaps import protocol as P
from test_experiments import _fi_world


# --- Seção 4.8: formas de falha e início
def test_rampa_chega_a_um_em_40_ciclos_e_o_degrau_vale_um_de_t0_em_diante():
    """g(tau) = 1[tau >= 0] (degrau) e min(tau/40, 1) (rampa), com tau = ciclo - t0."""
    from pdm_cmaps.experiments.fault_injection import RAMP_LEN, fault_profile

    c, t0 = np.arange(1, 201), 60
    assert RAMP_LEN == 40
    step, ramp = fault_profile("degrau", c, t0), fault_profile("rampa", c, t0)
    assert (step[c < t0] == 0).all() and (step[c >= t0] == 1).all()
    assert (ramp[c < t0] == 0).all() and ramp[c == t0 + 39].item() == 1.0 and (ramp[c >= t0 + 39] == 1.0).all()
    assert (np.diff(ramp[(c >= t0) & (c <= t0 + 39)]) > 0).all()  # sobe de forma estritamente crescente até 1


def test_vies_soma_m_sigma_so_ao_t50_e_variancia_soma_ruido_aos_13_sensores():
    from pdm_cmaps.experiments import fault_injection as fi

    _, world = _fi_world()
    rng = np.random.default_rng(0)
    eng = world.test[world.test["unit_id"] == int(world.test["unit_id"].iloc[0])].sort_values("cycle")
    base = fi.healthy_surrogate(eng, 120, 50, rng)
    t0 = 60
    bias = fi.delta_z(world, base, "vies_sensor", 1.5, t0, rng)
    j = fi.INJECT_SENSORS.index("T50")
    assert fi.BIAS_SENSOR == "T50" and len(fi.INJECT_SENSORS) == 13
    assert np.allclose(bias[:, [k for k in range(13) if k != j]], 0.0)
    assert np.allclose(bias[base["cycle"] >= t0, j], 1.5) and np.allclose(bias[base["cycle"] < t0, j], 0.0)
    var = fi.delta_z(world, base, "variancia", 2.0, t0, np.random.default_rng(1))
    on = (base["cycle"] >= t0).to_numpy()
    assert np.allclose(var[~on], 0.0) and (var[on] != 0).all()  # ruído em todos os 13 sensores depois de t0
    assert var[on].std() == pytest.approx(2.0, rel=0.1)


def test_rampa_restrita_a_um_regime_so_age_naquele_regime():
    from pdm_cmaps.experiments import fault_injection as fi

    _, world = _fi_world()
    eng = world.test[world.test["unit_id"] == int(world.test["unit_id"].iloc[0])].sort_values("cycle")
    base = fi.healthy_surrogate(eng, 120, 50, np.random.default_rng(0))
    base["regime_id"] = np.where(np.arange(len(base)) % 2 == 0, world.main_regime, world.main_regime + 1)
    dz = fi.delta_z(world, base, "um_regime", 1.0, 60, np.random.default_rng(0))
    fora = (base["regime_id"] != world.main_regime).to_numpy()
    assert np.allclose(dz[fora], 0.0) and np.abs(dz[~fora & (base["cycle"] >= 100).to_numpy()]).sum() > 0


def test_inicio_da_falha_e_h_mais_10_e_o_protocolo_tem_seis_controles_e_duas_replicas():
    from pdm_cmaps.experiments import fault_detection_study as fd

    _, world = _fi_world()
    _, meta = fd.build_series(world, seed=0, n_ctrl=6, n_rep=2)
    assert set(meta.loc[meta["role"] == "falha", "t0"]) == {world.H + 10}
    n_rec = meta.loc[meta["role"] == "controle", "recipient"].nunique()
    assert (meta.loc[meta["role"] == "controle"].groupby("recipient").size() == 6).all() and n_rec > 0
    sig = inspect.signature(fd.run_one).parameters
    assert (sig["n_ctrl"].default, sig["n_rep"].default) == (6, 2)
    assert P.N_REPS_HARD == 2 and P.H_INJECTION + 10 == 35  # t0 = 35 com H = 25 (Tabela 4.2 e CSVs de poder)


def test_serie_saudavel_so_usa_ciclos_com_rul_de_pelo_menos_125():
    from pdm_cmaps.experiments import fault_detection_study as fd
    from pdm_cmaps.domain.schema import DEFAULT_RUL_CAP

    _, world = _fi_world()
    eng = world.test[world.test["unit_id"] == int(world.test["unit_id"].iloc[0])].sort_values("cycle")
    base = fd.bootstrap_series(eng, 300, np.random.default_rng(0))
    assert DEFAULT_RUL_CAP == 125 and len(base) == 300 and base["cycle"].tolist() == list(range(1, 301))
    assert (base["rul_true"] >= 125).all()
    pool = set(eng.loc[eng["rul_true"] >= 125, "T50"].round(9))
    assert set(base["T50"].round(9)) <= pool  # só valores do próprio motor, nunca de ciclos degradados


def test_sorteio_das_falhas_respeita_os_limites_de_magnitude_e_de_inicio():
    from pdm_cmaps.experiments import fault_hard_study as fh

    _, world = _fi_world()
    rng = np.random.default_rng(5)
    H = 50
    specs = [fh.draw_fault(world, rng, H) for _ in range(400)]
    proc = [s["mag"] for s in specs if s["family"] == "processo"]
    sens = [s["mag"] for s in specs if s["family"] == "sensor"]
    assert fh.PROC_MAG == (0.03, 0.40) and fh.T0_RANGE == (10, 60)
    assert min(proc) >= 0.03 and max(proc) <= 0.40 and proc and sens
    assert {s["t0"] for s in specs} <= set(range(H + 10, H + 61))
    assert {len(s["sensors"]) for s in specs if s["family"] == "processo"} <= {3, 6, 13}
    assert {len(s["sensors"]) for s in specs if s["family"] == "sensor"} == {1}


# --- Seção 4.3: cartas
def test_ewma_do_modulo_parte_da_media_saudavel_de_abs_z_e_nao_de_zero():
    from pdm_cmaps.detection.spc import StatisticalAnomalyDetector

    det = StatisticalAnomalyDetector(ewma_alpha=0.10).calibrate(np.random.default_rng(0).normal(0, 1, 500))
    m = det.abs_z_mean
    assert m > 0.5  # ~ sqrt(2/pi) = 0,80 para ruído gaussiano
    first = det.ewma_abs_z(np.array([m]))[0]
    assert first == pytest.approx(m)               # um |z| igual à média saudável mantém a EWMA onde começou
    assert det.ewma_abs_z(np.full(5, m))[-1] == pytest.approx(m)


def test_mewma_usa_lambda_010_e_o_limite_e_quantil_do_t2_com_alpha_0027():
    from pdm_cmaps.detection.multivariate import MultivariateResidualMonitor

    mv = MultivariateResidualMonitor()
    assert (mv.lam, mv.alpha, mv.k) == (0.10, 0.0027, 2)


# --- Seção 4.3 e 4.4: modelos
def test_sensor_virtual_usa_extra_trees_de_60_arvores_e_profundidade_12():
    from pdm_cmaps.detection.virtual_sensor import VirtualSensor

    est = VirtualSensor().estimator
    assert type(est).__name__ == "ExtraTreesRegressor"
    assert (est.n_estimators, est.max_depth) == (60, 12)


def test_perda_nasa_limita_a_diferenca_a_30_ciclos_e_pune_mais_o_erro_tardio():
    from pdm_cmaps.modeling.gbdt import nasa_xgboost_objective

    y = np.zeros(3)
    g_perto, h_perto = nasa_xgboost_objective(y, np.array([30.0, 60.0, 500.0]))
    assert np.allclose(g_perto, g_perto[0]) and np.allclose(h_perto, h_perto[0])  # além de +30 o gradiente satura
    g_cedo, _ = nasa_xgboost_objective(y, np.array([-30.0, -60.0, -500.0]))
    assert np.allclose(g_cedo, g_cedo[0])
    # a penalidade da previsão tardia é mais íngreme (escala 10) que a da precoce (escala 13)
    assert abs(nasa_xgboost_objective(np.zeros(1), np.array([10.0]))[0][0]) > abs(nasa_xgboost_objective(np.zeros(1), np.array([-10.0]))[0][0])


# --- Seção 4.5: conformal
def test_intervalo_conformal_fica_truncado_em_zero_e_125():
    from pdm_cmaps.monitoring.uncertainty import ConformalRULInterval

    rng = np.random.default_rng(0)
    y = rng.uniform(0, 125, 600)
    pred = np.clip(y + rng.normal(0, 20, 600), 0, 125)
    ci = ConformalRULInterval(alpha=0.10).fit(y, pred)
    lo, hi = ci.predict_interval(np.array([0.0, 3.0, 60.0, 124.0, 125.0]))
    assert (lo >= 0).all() and (hi <= 125).all() and (lo <= hi).all()
    assert ci.rul_cap == 125.0 and ci.alpha == 0.10 and ci.n_bins == 3  # nível de 90% e três faixas (tercis)
