# Slides → dados → código

Referência: `Slides apresentação-tcc.pdf` (54 páginas, repositório de documentação). CSVs em `tcc-writing/tables/`.
"Só CSV" significa que o número está versionado, mas o estudo que o gera não faz parte deste repositório.

| Slide | O que aparece | CSV | Como regenerar |
|---|---|---|---|
| 5 | Os quatro subconjuntos | dados brutos `data/CMaps/` | contagem direta |
| 6 | Variação e z de 7 sensores (FD001) | dados brutos | sem script |
| 7 | Desvios por modo de falha (HPC × fan) | `assinaturas_modo_falha_eol.csv` | só CSV |
| 11 | T50 bruto × resíduo; 99,5% da variância | `regime_variance_by_subset.csv` | `monitoring.layer`; `figuras/novas.py` |
| 15, 18–25 | Motor 5: z, EWMA, MEWMA, CQR | `data/real/` (repo dos slides) | `python -m pdm_cmaps --subset FD004` + `scripts/` do repo dos slides |
| 26–28 | Protocolo da injeção cega | (texto) | `experiments/injecao/` |
| 29, 32 | Poder, atraso, magnitude mínima | `pareado_far_resumo.csv`, `magnitude_minima_detectavel.csv` | `experiments.injecao.fault_detection_study` |
| 29 | IC 95% do ganho | `contrastes_ic_principal.csv`, `poder_ic_principal.csv` | `experiments.injecao.poder_bootstrap` |
| 29 | +25 pontos com blocos | `teste_bloco_*.csv` | só CSV |
| 30 | Média do regime × Extra Trees | `decomposicao_regime_modelo.csv` | só CSV (o braço "bruto" sai de `fault_detection_study`) |
| 31 | Correção do nível do motor | `poder_ic_{principal,so_t50}.csv`, `contrastes_ic_{principal,so_t50}.csv` | `poder_bootstrap --config {principal,so_t50}` |
| 33 | Motores originais, com correção | `monitoring_repeated_spc{,_mv}_summary.csv` | `python -m pdm_cmaps.monitoring.layer` |
| 33 | Motores originais, sem correção | `native_mewma_offset_resumo.csv`, `native_offset_fora_janela_resumo.csv` | só CSV |
| 34 | Motor 179 | `results/.../envelope_scored_trace_h50.csv` | `figuras/revisao.py` |
| 35 | Alarme dentro da regra de retirada | `monitoring_repeated_{summary,costs_summary}.csv` | `monitoring.layer` |
| 39, 42, 52 | Janelas e padronização escolhidas | `hiperparametros_escolhidos.csv`, `data/hiperparametros/` | busca Optuna fora deste repositório |
| 41–42 | RMSE no teste oficial | `rul_oficial_*.csv`, `rul_ajustado_*.csv` | `experiments.rul.benchmark_oficial_completo --part {main,extras,boosting,tuned}` |
| 40, 43 | Cobertura e largura dos intervalos | `monitoring_repeated_uncertainty_summary.csv`, `conformal_*.csv` | `monitoring.layer` (a comparação com Mondrian é só CSV) |
| 45 | Exemplo do custo (números ilustrativos) | (texto) | `monitoring.alerts.maintenance_cost` |
| 46–47 | Custo com XGBoost ajustado | `conformal_modelo_ajustado_custos.csv` | `monitoring.layer` (mesmo modelo) |

`margin_check_point_thresholds_raw.csv` não aparece nos slides; fica porque `make_figuras.py`, do repositório dos slides, o lê.
