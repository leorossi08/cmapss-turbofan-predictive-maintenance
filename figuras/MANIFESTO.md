# Manifesto das figuras usadas nos slides

Só as figuras de dados que aparecem no deck de referência (54 páginas). Saída de `python figuras/gerar.py` em `figuras/saida/`.

| Slide | Figura na monografia | Arquivo no PDF | Script |
|---|---|---|---|
| 11 | 1.1 | `F24_bruto_vs_residuo.png` | `figuras/novas.py` |
| 30 | 5.1 | `F23_decomposicao_ganho.png` | `figuras/consistencia.py` |
| 32 | 5.2 | `F12_deteccao_acumulada.png` | `figuras/deteccao.py` (exige antes o estudo de injeção) |
| 34 | 5.3 | `F05_carta_controle_residuo_fd004.png` | `figuras/revisao.py --so f05` |
| 43 | 5.4 | `F27_conformal_ajustado_cqr.png` | `figuras/consistencia.py` (lê trajetórias versionadas em `results/estudos_complementares/`) |

Os gráficos do motor 5 (slides 15, 18–20, 23 e 25) são gerados no repositório dos slides (`scripts/` e `make_figuras_reais.py`).
