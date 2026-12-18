# Slides → dados → código

Referência: `Slides apresentação-tcc.pdf` (54 páginas, repositório de documentação). CSVs versionados em `tables/`.

Para refazer as tabelas em `results/tables/` e compará-las com `tables/` (nunca são sobrescritas):

```bash
python -m pdm_cmaps --steps monitoring detection bootstrap injection complementary --seeds 42 7 123
python -m pdm_cmaps --steps benchmark --subsets FD004 --seeds 42 7 123
```

`C.` abaixo é `python -m pdm_cmaps.experiments.complementary --studies`.

Situação: **igual** = refeito e idêntico ao CSV; **a conferir** = há código, mas a comparação ainda não terminou; **difere** = ver a nota.

| Slide | O que aparece | CSV | Como regenerar | Situação |
|---|---|---|---|---|
| 5 | Os quatro subconjuntos | dados brutos `data/CMaps/` | contagem direta | — |
| 6 | Variação e z de 7 sensores (FD001) | `results/tables/variacao_sensores_fd001.csv` | `C. sensors` | igual aos slides |
| 7 | Desvios por modo de falha (HPC × fan) | `assinaturas_modo_falha_eol.csv` | `C. failure_modes` | igual |
| 11 | T50 bruto × resíduo; 99,5% da variância | `regime_variance_by_subset.csv` | `--steps monitoring`; `figures/raw_vs_residual.py` | igual |
| 15, 18–25 | Motor 5: z, EWMA, MEWMA, CQR | `data/real/` (repo dos slides) | `--steps monitoring --subsets FD004` + `scripts/` do repo dos slides | — |
| 26–28 | Protocolo da injeção cega | (texto) | `experiments/injection/` | — |
| 29, 32 | Poder, atraso, magnitude mínima | `pareado_far_resumo.csv`, `magnitude_minima_detectavel.csv` | `--steps detection` (H = 25, 35 e 50) | a conferir (H = 35 e 50) |
| 29 | IC 95% do ganho | `contrastes_ic_principal.csv`, `poder_ic_principal.csv` | `--steps bootstrap` | igual |
| 29 | +25 pontos com blocos | `teste_bloco_*.csv` | `C. blocks tables` | a conferir (o ganho, calculado do CSV por semente, é igual) |
| 30 | Média do regime × Extra Trees | `decomposicao_regime_modelo.csv` | `C. decomposition tables` | a conferir |
| 31 | Correção do nível do motor | `poder_ic_{principal,so_t50}.csv`, `contrastes_ic_{principal,so_t50}.csv` | `--steps bootstrap` | igual |
| 33 | Motores originais, com correção | `monitoring_repeated_spc{,_mv}_summary.csv` | `--steps monitoring` | igual |
| 33 | Motores originais, sem correção | `native_mewma_offset_resumo.csv`, `native_offset_fora_janela_resumo.csv` | `C. native` | igual |
| 34 | Motor 179 | `results/.../envelope_scored_trace_h50.csv` | `figures/control_chart.py` | — |
| 35 | Alarme dentro da regra de retirada | `monitoring_repeated_{summary,costs_summary}.csv` | `--steps monitoring` | difere nos custos (1) |
| 39, 42, 52 | Janelas e padronização escolhidas | `hiperparametros_escolhidos.csv`, `data/hiperparametros/` | `C. tables`; nova busca: `experiments.rul.hyperparameter_search` (2) | igual |
| 41–42 | RMSE no teste oficial | `rul_oficial_*.csv`, `rul_ajustado_*.csv` | `--steps benchmark`, depois `C. tables` | a conferir |
| 40, 43 | Cobertura e largura dos intervalos | `monitoring_repeated_uncertainty_summary.csv`, `conformal_*.csv` | `--steps monitoring`; `C. conformal tables` | cobertura difere (1); Mondrian × CQR a conferir |
| 45 | Exemplo do custo (números ilustrativos) | (texto) | `monitoring.alerts.maintenance_cost` | — |
| 46–47 | Custo com XGBoost ajustado | `conformal_modelo_ajustado_custos.csv` | `C. conformal` | a conferir |

Também há o ablativo sem P15 e epr (`C. exogeneity`) e o limite sintético do MEWMA (`C. native`).

1. Os CSVs versionados de custo e cobertura vêm do modelo de referência anterior (LightGBM); o monitoramento atual usa o XGBoost ajustado com CQR.
2. Uma nova busca pode escolher outros hiperparâmetros e mudar os números de RUL. A execução padrão usa os de `data/hiperparametros/`. Requer `pip install -e ".[search]"`.
