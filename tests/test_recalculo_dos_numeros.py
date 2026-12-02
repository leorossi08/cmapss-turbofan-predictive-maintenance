"""Recalcula, a partir dos arquivos brutos do C-MAPSS e com o código do pacote, os números da monografia que são rápidos de obter,
e confere com o texto e com as tabelas versionadas.

POR QUE EXISTE: `test_numeros_da_monografia.py` só confere texto × CSV. Estes testes fecham a outra metade (código × CSV): se o código
mudar de modo que a tabela deixaria de ser reproduzida, eles falham sem esperar uma reexecução de horas dos estudos grandes.

Marcados `slow` (cada um leva de 3 a 15 s; rodar com `pytest -m slow`, ou `pytest -m "slow or not slow"` para tudo).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from pdm_cmaps import protocol as P
from pdm_cmaps.data.loader import CMapssLoader

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "tcc-writing" / "tables"

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def loader():
    return CMapssLoader()


def test_regime_explica_99_5_por_cento_da_variancia_do_t50_so_com_seis_regimes():
    """Seção 5.1 e Tabela B.1: 99,5% no FD004 (99,6% no FD002); nulo nos subconjuntos de regime único."""
    from pdm_cmaps.monitoring.layer import compute_regime_variance

    d = compute_regime_variance(["FD001", "FD002", "FD003", "FD004"], P.SEEDS)
    got = d.groupby("Subset")["Between_regime_pct"].mean()
    assert round(got["FD004"], 1) == 99.5
    assert round(got["FD002"], 1) == 99.6
    assert got["FD001"] < 1e-6 and got["FD003"] < 1e-6
    # e é o que está na tabela versionada
    tab = pd.read_csv(TABLES / "regime_variance_by_subset.csv").set_index("Subset")["Between_regime_pct_mean"]
    for s in got.index:
        assert got[s] == pytest.approx(tab[s], abs=1e-6)


def test_recuo_do_deslocamento_do_motor_com_seis_regimes():
    """Seção 4.3 e Tabela A.5: com H = 25, 22% dos pares motor-regime e 86% dos motores; com H = 50, 0,7% e 4%."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import taxa_fallback_deslocamento as tf

    esperado = pd.read_csv(TABLES / "taxa_fallback_deslocamento.csv")
    for subset in ("FD002", "FD004"):
        for H in (25, 50):
            r = tf.taxa(subset, H)
            e = esperado.query("Subset == @subset and H == @H").iloc[0]
            assert r["pares_com_menos_de_3_ciclos_pct"] == pytest.approx(e["pares_com_menos_de_3_ciclos_pct"], abs=0.01)
            assert r["motores_com_algum_recuo_pct"] == pytest.approx(e["motores_com_algum_recuo_pct"], abs=0.01)
    r25, r50 = tf.taxa("FD004", 25), tf.taxa("FD004", 50)
    assert (round(r25["pares_com_menos_de_3_ciclos_pct"]), round(r25["motores_com_algum_recuo_pct"])) == (22, 86)
    assert (round(r50["pares_com_menos_de_3_ciclos_pct"], 1), round(r50["motores_com_algum_recuo_pct"])) == (0.7, 4)


@pytest.mark.parametrize("subset,n_regimes,hpc,fan", [("FD004", 6, 148, 101), ("FD003", 1, 56, 44)])
def test_kmeans_k2_dos_modos_de_falha_no_treino(loader, subset, n_regimes, hpc, fan):
    """Seção 5.3: K-means (K = 2) nos vetores de fim de vida dos motores de treino. FD004: HPC 148 / fan 101; FD003: 56 / 44.

    No grupo fan, P30 e phi sobem e BPR cai (sinais invertidos em relação ao HPC)."""
    from pdm_cmaps.experiments.estudos_complementares import MULTIVARIATE_SENSORS, fit_failure_mode_kmeans

    _, _, _, z, _ = fit_failure_mode_kmeans(loader.load(subset), n_regimes, MULTIVARIATE_SENSORS, seed=42)
    assert z["modo"].value_counts().to_dict() == {"HPC": hpc, "Fan": fan}
    m = z.groupby("modo")[["P30", "phi", "BPR"]].mean()
    assert m.loc["Fan", "P30"] > 0 > m.loc["Fan", "BPR"] and m.loc["Fan", "phi"] > 0
    assert m.loc["HPC", "BPR"] > 0
    # valores do texto (em desvios-padrão saudáveis), tolerância de 0,05σ
    if subset == "FD004":
        assert m.loc["HPC", "P30"] == pytest.approx(-1.17, abs=0.05) and m.loc["HPC", "BPR"] == pytest.approx(3.06, abs=0.05)
        assert m.loc["Fan", "P30"] == pytest.approx(7.95, abs=0.05) and m.loc["Fan", "BPR"] == pytest.approx(-5.67, abs=0.05)


def test_silhueta_do_fd004_tem_pico_em_k6(loader):
    """Figura 5.1: a varredura de K pelas condições de voo padronizadas tem o pico em K = 6, com silhueta de 0,997."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    from pdm_cmaps.domain.schema import SETTING_COLUMNS

    df = loader.load("FD004")
    x = StandardScaler().fit_transform(df.sample(n=4000, random_state=42)[SETTING_COLUMNS].to_numpy(dtype=float))
    sil = {k: silhouette_score(x, KMeans(n_clusters=k, random_state=42, n_init=10).fit(x).labels_) for k in range(2, 9)}
    assert max(sil, key=sil.get) == 6
    assert round(sil[6], 3) == 0.997
