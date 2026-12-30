"""Gera as figuras da monografia a partir das tabelas e dos resultados deste repositório.

    python figures/generate.py --lista        # tabela Figura -> arquivo -> script
    python figures/generate.py 4.4           # gera só a Figura 4.4 (roda o script que a produz)
    python figures/generate.py --todas        # gera todas as que têm script

As imagens vão para figures/output/. As figuras estáticas (fotos e diagramas) não têm script aqui:
ficam no repositório do texto (ver README.md).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent

# número no PDF da monografia em sete capítulos -> (arquivo gerado, script, argumentos)
FIGURAS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "1.1": ("F30_regimes_de_voo.png", "regimes_voo.py", ()),
    "1.2": ("F24_bruto_vs_residuo.png", "raw_vs_residual.py", ()),
    "1.3": ("motor5-linha-do-tempo.png", "motor5_timeline.py", ()),
    "2.2": ("F28_voo_vs_desgaste.png", "flight_vs_wear.py", ()),
    "3.1": ("motor5-mewma.png", "motor5_charts.py", ()),
    "4.1": ("teste-cego-estagios.png", "teste_cego_estagios.py", ()),
    "4.2": ("F29_poder_por_orcamento.png", "operating_curve.py", ()),
    "4.3": ("F23_decomposicao_ganho.png", "gain_and_conformal.py", ()),
    "4.4": ("F12_deteccao_acumulada.png", "detection_curves.py", ()),
    "4.5": ("F05_carta_controle_residuo_fd004.png", "control_chart.py", ("--so", "f05")),
    "5.1": ("rul-joelho-125.png", "rul_teto.py", ()),
    "6.1": ("F27_conformal_ajustado_cqr.png", "gain_and_conformal.py", ()),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("figura", nargs="?", help="número da figura no PDF, ex.: 4.4")
    ap.add_argument("--lista", action="store_true")
    ap.add_argument("--todas", action="store_true")
    a = ap.parse_args()
    if a.lista or not (a.figura or a.todas):
        for n, (arq, script, args) in FIGURAS.items():
            print(f"Figura {n:>5}  {arq:50s} figures/{script} {' '.join(args)}")
        return 0
    if a.todas:
        # um script gera várias figuras: roda cada um uma vez, sem filtro 
        jobs = [(sc, ()) for sc in dict.fromkeys(sc for _, sc, _ in FIGURAS.values())]
    elif a.figura in FIGURAS:
        jobs = [(FIGURAS[a.figura][1], FIGURAS[a.figura][2])]
    else:
        print(f"Figura {a.figura}: sem script (estática ou fora da lista).", file=sys.stderr)
        return 2
    (AQUI / "output").mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(RAIZ / "src"), "MPLBACKEND": "Agg"}
    for script, args in jobs:
        print(f"> figures/{script} {' '.join(args)}", flush=True)
        r = subprocess.run([sys.executable, str(AQUI / script), *args], cwd=RAIZ, env=env)
        if r.returncode:
            return r.returncode
    faltam = [arq for n, (arq, _, _) in FIGURAS.items() if (a.todas or n == a.figura) and not (AQUI / "output" / arq).exists()]
    if faltam:
        print("NÃO GERADAS:", *faltam, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
