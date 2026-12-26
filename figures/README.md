# Figuras de dados dos slides e da monografia

Só as figuras de dados que aparecem no deck de referência (54 páginas). Saída de `python figures/generate.py` em `figures/output/`. Os scripts leem apenas o que a sua execução gerou em `results/`; rode antes `--steps detection complementary`.

| Slide | Figura na monografia | Arquivo no PDF | Script |
|---|---|---|---|
| 11 | 1.1 | `F24_bruto_vs_residuo.png` | `figures/raw_vs_residual.py` |
| - | 2.2 (versão reescrita) | `F28_voo_vs_desgaste.png` | `figures/flight_vs_wear.py` (só dados brutos) |
| 30 | 5.2 | `F23_decomposicao_ganho.png` | `figures/gain_and_conformal.py` |
| 32 | 5.3 | `F12_deteccao_acumulada.png` | `figures/detection_curves.py` (exige antes o estudo de injeção) |
| 34 | 5.4 | `F05_carta_controle_residuo_fd004.png` | `figures/control_chart.py --so f05` |
| 43 | 5.5 | `F27_conformal_ajustado_cqr.png` | `figures/gain_and_conformal.py` (exige antes `--steps complementary`) |

Os gráficos do motor 5 (slides 15, 18–20, 23 e 25) são gerados no repositório dos slides (`scripts/` e `make_figuras_reais.py`).
