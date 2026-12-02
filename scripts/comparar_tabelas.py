"""Compara duas pastas de tabelas (por exemplo, a versionada e a de uma reexecução) arquivo a arquivo e célula a célula.

Uso (da raiz):
    python scripts/comparar_tabelas.py tcc-writing/tables ../reproducao/tcc-writing/tables [--tol 0.05] [--saida comparacao.csv]

Para cada CSV presente nas duas pastas, alinha as linhas pelas colunas de texto (subconjunto, detector, modelo...) e pelas colunas de
configuração (semente, H, magnitude...), e mede a maior diferença absoluta em cada coluna numérica. Uma diferença acima de `--tol`
(padrão 0,05, a meia unidade da primeira casa decimal que a monografia imprime) conta como divergência.

Saída: um resumo na tela (idênticos, dentro da tolerância, divergentes, só em uma pasta) e, com `--saida`, um CSV com uma linha por
(arquivo, coluna) divergente. Código de saída 1 se houver divergência ou arquivo faltando na reexecução.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# colunas numéricas que identificam a linha (configuração), não resultado
CHAVES_NUMERICAS = {"seed", "Seed", "H", "magnitude", "t0", "budget", "Cost_ratio", "Lead", "Regimes", "n_seeds", "Runs", "Seeds",
                    "engine_offset", "K", "k", "n_sensores", "Janela"}


def chaves(d: pd.DataFrame) -> list[str]:
    return [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c]) or c in CHAVES_NUMERICAS]


def comparar_arquivo(a: Path, b: Path, tol: float) -> tuple[str, list[dict]]:
    da, db = pd.read_csv(a), pd.read_csv(b)
    if da.equals(db):
        return "idêntico", []
    if list(da.columns) != list(db.columns):
        return "colunas diferentes", [{"coluna": "(colunas)", "detalhe": f"{sorted(set(da.columns) ^ set(db.columns))}"}]
    k = chaves(da)
    if k and not da.duplicated(k).any() and not db.duplicated(k).any():
        m = da.merge(db, on=k, how="outer", suffixes=("_a", "_b"), indicator=True)
        so_a, so_b = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
        m = m[m["_merge"] == "both"]
        pares = [(c, m[f"{c}_a"], m[f"{c}_b"]) for c in da.columns if c not in k]
    else:  # sem chave única: compara na ordem das linhas
        so_a = so_b = 0
        if len(da) != len(db):
            return "linhas diferentes", [{"coluna": "(linhas)", "detalhe": f"{len(da)} contra {len(db)}"}]
        pares = [(c, da[c], db[c]) for c in da.columns if c not in k]
    problemas = []
    if so_a or so_b:
        problemas.append({"coluna": "(linhas)", "detalhe": f"{so_a} só na primeira, {so_b} só na segunda"})
    maior = 0.0
    for c, x, y in pares:
        x, y = pd.to_numeric(x, errors="coerce").to_numpy(float), pd.to_numeric(y, errors="coerce").to_numpy(float)
        nan_diff = np.isnan(x) != np.isnan(y)
        both = ~np.isnan(x) & ~np.isnan(y) & ~(np.isinf(x) & np.isinf(y) & (x == y))
        dif = float(np.max(np.abs(x[both] - y[both]))) if both.any() else 0.0
        maior = max(maior, dif)
        if dif > tol or nan_diff.any():
            problemas.append({"coluna": c, "maior_diferenca": dif, "linhas_acima_da_tol": int((np.abs(x[both] - y[both]) > tol).sum()),
                              "nan_so_em_uma": int(nan_diff.sum()), "detalhe": ""})
    if problemas:
        return "divergente", problemas
    return f"dentro da tolerância (maior diferença {maior:.3g})", []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("original", type=Path)
    ap.add_argument("nova", type=Path)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args(argv)
    fa = {p.name: p for p in sorted(a.original.glob("*.csv"))}
    fb = {p.name: p for p in sorted(a.nova.glob("*.csv"))}
    linhas, contagem = [], {}
    for nome in sorted(fa.keys() | fb.keys()):
        if nome not in fb:
            estado, probs = "falta na reexecução", []
        elif nome not in fa:
            estado, probs = "só na reexecução", []
        else:
            estado, probs = comparar_arquivo(fa[nome], fb[nome], a.tol)
        grupo = estado.split(" (")[0]
        contagem[grupo] = contagem.get(grupo, 0) + 1
        if grupo not in ("idêntico", "dentro da tolerância"):
            print(f"{estado:>22}  {nome}")
            for p in probs[:8]:
                print(f"{'':>24}{p['coluna']}: {p.get('detalhe') or 'maior diferença %.4g em %d linhas' % (p['maior_diferenca'], p['linhas_acima_da_tol'])}")
        linhas += [{"arquivo": nome, "estado": estado, **p} for p in (probs or [{}])]
    print("\nResumo: " + ", ".join(f"{n} {g}" for g, n in sorted(contagem.items())))
    if a.saida:
        pd.DataFrame(linhas).to_csv(a.saida, index=False)
        print(f"Detalhes: {a.saida}")
    ruim = contagem.get("divergente", 0) + contagem.get("falta na reexecução", 0) + contagem.get("colunas diferentes", 0) + contagem.get("linhas diferentes", 0)
    return 1 if ruim else 0


if __name__ == "__main__":
    sys.exit(main())
