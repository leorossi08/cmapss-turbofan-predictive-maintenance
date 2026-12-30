# Figuras de dados dos slides e da monografia

As figuras de dados que aparecem no deck de referência (54 páginas) e na monografia. A numeração da monografia é a da versão em sete capítulos; "—" indica figura que não está no deck. Saída de `python figures/generate.py` em `figures/output/`. Os scripts leem apenas o que a sua execução gerou em `results/`; rode antes `--steps detection monitoring complementary`. A Figura 2.1 é um desenho, e o seu script está no repositório da monografia, em `explicativos/`. As Figuras 4.1 e 5.1 também são desenhos, mas seguem o estilo das figuras de dados e por isso os scripts estão aqui.

| Slide | Figura na monografia | Arquivo no PDF | Script |
|---|---|---|---|
| — | 1.1 | `F30_regimes_de_voo.png` | `figures/regimes_voo.py` |
| 11 | 1.2 | `F24_bruto_vs_residuo.png` | `figures/raw_vs_residual.py` |
| — | 1.3 | `motor5-linha-do-tempo.png` | `figures/motor5_timeline.py` (exige antes `--steps monitoring --subsets FD004`) |
| — | 2.2 | `F28_voo_vs_desgaste.png` | `figures/flight_vs_wear.py` (só dados brutos) |
| — | 3.1 | `motor5-mewma.png` | `figures/motor5_charts.py` (só dados brutos) |
| — | 4.1 | `teste-cego-estagios.png` | `figures/teste_cego_estagios.py` (sem dados) |
| — | 4.2 | `F29_poder_por_orcamento.png` | `figures/operating_curve.py` (exige antes o estudo de injeção) |
| 30 | 4.3 | `F23_decomposicao_ganho.png` | `figures/gain_and_conformal.py` |
| 32 | 4.4 | `F12_deteccao_acumulada.png` | `figures/detection_curves.py` (exige antes o estudo de injeção) |
| 34 | 4.5 | `F05_carta_controle_residuo_fd004.png` | `figures/control_chart.py --so f05` |
| — | 5.1 | `rul-joelho-125.png` | `figures/rul_teto.py` (sem dados) |
| 43 | 6.1 | `F27_conformal_ajustado_cqr.png` | `figures/gain_and_conformal.py` (exige antes `--steps complementary`) |

Os gráficos do motor 5 (slides 15, 18–20, 23 e 25) que aparecem no deck são gerados no repositório dos slides (`scripts/` e `make_figuras_reais.py`).
