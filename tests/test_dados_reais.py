"""Dados reais do C-MAPSS: o tamanho dos arquivos (Tabela 4.1) e a divisão por motor que gerou os números da monografia.

POR QUE EXISTE: os testes de `test_data.py` usam dados sintéticos e garantem a MECÂNICA da divisão (sem vazamento, estratificada).
Estes conferem os DADOS: que os arquivos lidos são os da Tabela 4.1 e que `split_engine_units` ainda produz, motor a motor, a mesma
divisão das sementes 42, 7 e 123. Se uma mudança no código (ou numa biblioteca) alterar quais motores caem no holdout, todas as
tabelas de resultados deixam de corresponder ao código, e este teste falha.

`tests/dados/divisao_por_motor.csv` guarda as listas de holdout congeladas (geradas com o código de 2026-12-02 e conferidas contra
`results/maintenance_guide_fd004/tables/rul_holdout_predictions.csv`). Mudar a divisão de propósito exige reexecutar os estudos e
atualizar esse arquivo no mesmo commit.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pdm_cmaps import protocol as P
from pdm_cmaps.data.loader import CMapssLoader
from pdm_cmaps.data.splits import split_engine_units

ROOT = Path(__file__).resolve().parent.parent
DIVISAO = Path(__file__).resolve().parent / "dados" / "divisao_por_motor.csv"

# Tabela 4.1: motores e linhas (ciclos) de cada arquivo
TABELA_4_1 = {
    #        motores (treino, teste), linhas (treino, teste)
    "FD001": ((100, 100), (20_631, 13_096)),
    "FD002": ((260, 259), (53_759, 33_991)),
    "FD003": ((100, 100), (24_720, 16_596)),
    "FD004": ((249, 248), (61_249, 41_214)),
}


@pytest.fixture(scope="module")
def loader():
    return CMapssLoader()


@pytest.mark.parametrize("subset", sorted(TABELA_4_1))
def test_tabela_4_1_motores_e_linhas(loader, subset):
    (mot_tr, mot_te), (lin_tr, lin_te) = TABELA_4_1[subset]
    train = loader.load(subset)
    test, rul = loader.load_test(subset)
    assert (train["unit_id"].nunique(), test["unit_id"].nunique()) == (mot_tr, mot_te)
    assert (len(train), len(test)) == (lin_tr, lin_te)
    assert len(rul) == mot_te  # um valor de RUL verdadeira por motor de teste


def test_motores_de_teste_mais_curtos_que_a_janela_no_fd004(loader):
    """Seção 4.4: 248 motores de 19 a 486 ciclos; 11 com menos de 30, 16 < 40, 20 < 50 e 26 < 60 (nenhum é excluído)."""
    test, _ = loader.load_test("FD004")
    n = test.groupby("unit_id")["cycle"].max()
    assert (len(n), n.min(), n.max()) == (248, 19, 486)
    assert [int((n < w).sum()) for w in (30, 40, 50, 60)] == [11, 16, 20, 26]


def _divisao_congelada() -> pd.DataFrame:
    d = pd.read_csv(DIVISAO)
    d["motores_holdout"] = d["motores_holdout"].map(lambda s: sorted(int(x) for x in str(s).split()))
    return d


def test_a_divisao_congelada_cobre_todos_os_subconjuntos_e_sementes():
    d = _divisao_congelada()
    assert set(zip(d["subconjunto"], d["semente"])) == {(s, seed) for s in TABELA_4_1 for seed in P.SEEDS}


@pytest.mark.parametrize("seed", P.SEEDS)
@pytest.mark.parametrize("subset", sorted(TABELA_4_1))
def test_divisao_por_motor_reproduz_a_lista_congelada(loader, subset, seed):
    frame = loader.load(subset)
    train, holdout = split_engine_units(frame, test_ratio=P.TEST_RATIO, random_state=seed)
    row = _divisao_congelada().query("subconjunto == @subset and semente == @seed").iloc[0]
    assert sorted(int(u) for u in holdout) == row["motores_holdout"]
    assert (len(train), len(holdout)) == (row["n_treino"], row["n_holdout"])
    assert not set(train) & set(holdout)
    assert len(train) + len(holdout) == frame["unit_id"].nunique()


def test_motores_88_e_15_do_fd004_estao_no_holdout_da_semente_42(loader):
    """Os motores das Figuras 4.5, 4.6 e 5.19 (holdout do FD004) precisam estar no holdout da semente dos resultados."""
    _, holdout = split_engine_units(loader.load("FD004"), test_ratio=P.TEST_RATIO, random_state=42)
    assert {15, 88, 116, 179, 191, 204} <= set(int(u) for u in holdout)


def test_previsoes_de_holdout_salvas_usam_a_divisao_da_semente_42(loader):
    """As tabelas do guia de manutenção do FD004 vêm do holdout da semente 42 (62 motores)."""
    f = ROOT / "results" / "maintenance_guide_fd004" / "tables" / "rul_holdout_predictions.csv"
    if not f.exists():
        pytest.skip(f"{f} ausente")
    _, holdout = split_engine_units(loader.load("FD004"), test_ratio=P.TEST_RATIO, random_state=42)
    saved = pd.read_csv(f, usecols=["unit_id"])["unit_id"].unique()
    assert sorted(int(u) for u in saved) == sorted(int(u) for u in holdout)
