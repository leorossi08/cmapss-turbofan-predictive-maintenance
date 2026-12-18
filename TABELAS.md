# Slides → dados → código

Referência: `Slides apresentação-tcc.pdf` (54 páginas, repositório de documentação). CSVs versionados em `tables/`.

Para refazer as tabelas em `results/tables/` e compará-las com `tables/` (nunca são sobrescritas):

```bash
python -m pdm_cmaps --steps monitoring detection bootstrap injection complementary --seeds 42 7 123
python -m pdm_cmaps --steps benchmark --seeds 42 7 123        # quatro subconjuntos; várias horas
python -m pdm_cmaps.experiments.complementary --studies tables compare
```

`C.` abaixo é `python -m pdm_cmaps.experiments.complementary --studies`.

Situação: **igual** = refeito e idêntico ao CSV; **próximo** e **difere** = ver a nota.

| Slide | O que aparece | CSV | Como regenerar | Situação |
|---|---|---|---|---|
| 5 | Os quatro subconjuntos | dados brutos `data/CMaps/` | contagem direta | — |
| 6 | Variação e z de 7 sensores (FD001) | `results/tables/variacao_sensores_fd001.csv` | `C. sensors` | igual aos slides |
| 7 | Desvios por modo de falha (HPC × fan) | `assinaturas_modo_falha_eol.csv` | `C. failure_modes` | igual |
| 11 | T50 bruto × resíduo; 99,5% da variância | `regime_variance_by_subset.csv` | `--steps monitoring figures` | igual |
| 15, 18–25 | Motor 5: z, EWMA, MEWMA, CQR | `data/real/` (repo dos slides) | `--steps monitoring --subsets FD004` + `scripts/` do repo dos slides | — |
| 26–28 | Protocolo da injeção cega | (texto) | `experiments/injection/` | — |
| 29, 32 | Poder, atraso, magnitude mínima | `pareado_far_resumo.csv`, `magnitude_minima_detectavel.csv` | `--steps detection` (H = 25, 35 e 50) | igual |
| 29 | IC 95% do ganho | `contrastes_ic_principal.csv`, `poder_ic_principal.csv` | `--steps bootstrap` | igual |
| 29 | +25 pontos com blocos | `teste_bloco_*.csv` | `C. blocks tables` | igual |
| 30 | Média do regime × Extra Trees | `decomposicao_regime_modelo.csv` | `C. decomposition tables` | igual |
| 31 | Correção do nível do motor | `poder_ic_{principal,so_t50}.csv`, `contrastes_ic_{principal,so_t50}.csv` | `--steps bootstrap` | igual |
| 33 | Motores originais, com correção | `monitoring_repeated_spc{,_mv}_summary.csv` | `--steps monitoring` | igual |
| 33 | Motores originais, sem correção | `native_mewma_offset_resumo.csv`, `native_offset_fora_janela_resumo.csv` | `C. native` | igual |
| 34 | Motor 179 | `results/complementary/virtual_sensor_residuals_t50_h50.csv` | `--steps figures` | igual |
| 35 | Alarme dentro da regra de retirada | `monitoring_repeated_{summary,costs_summary}.csv` | `--steps monitoring` | difere (1) |
| 39, 42, 52 | Janelas e padronização escolhidas | `hiperparametros_escolhidos.csv`, `data/hiperparametros/` | `C. tables`; nova busca: `experiments.rul.hyperparameter_search` (2) | igual |
| 41–42 | RMSE no teste oficial, padrão | `rul_oficial_*.csv` | `--steps benchmark`, depois `C. tables` | igual em CPU (3) |
| 41–42 | RMSE no teste oficial, ajustado | `rul_ajustado_*.csv` | `--steps benchmark`, depois `C. tables` | tabulares iguais; redes variam (3) |
| 40, 43 | Cobertura e largura dos intervalos | `monitoring_repeated_uncertainty_summary.csv` | `--steps monitoring` | igual aos slides (1); o CSV versionado é do modelo antigo |
| — | Largura na zona crítica, versão Mondrian | `conformal_largura_zona_critica.csv` | sem gerador no código atual | não refeito |
| 45 | Exemplo do custo (números ilustrativos) | (texto) | `monitoring.alerts.maintenance_cost` | — |
| 46–47 | Custo com XGBoost ajustado | `results/monitoring_repeated/tables/monitoring_repeated_costs_summary.csv` | `--steps monitoring` | igual aos slides, exceto uma célula (4) |
| — | Faixas fixas × CQR no modelo ajustado | `conformal_modelo_ajustado_{resumo,custos}.csv` | `C. conformal` | próximo (5) |

Também há o ablativo sem P15 e epr (`C. exogeneity`) e o limite sintético do MEWMA (`C. native`).

1. Os CSVs versionados de custo, cobertura e largura vêm do modelo de referência anterior (LightGBM). Os slides usam o XGBoost ajustado com CQR, que o monitoramento reproduz (cobertura 95%, 88% na zona crítica, largura ~49). O LightGBM de referência, refeito em `C. conformal`, é idêntico ao CSV versionado.
2. Uma nova busca pode escolher outros hiperparâmetros e mudar os números de RUL. A execução padrão usa os de `data/hiperparametros/`. Requer `pip install -e ".[search]"`.
3. Conferido em 18/12/2026. No teste padrão, as 312 linhas comparáveis refeitas em CPU saíram idênticas; as refeitas em GPU (T4) diferem em até 3 ciclos. No ajustado, os modelos tabulares saíram idênticos e as redes diferem em geral até 2 ciclos, inclusive 8 linhas em CPU (até 0,9). A exceção é o Transformer do FD003, semente 123: o valor publicado (29,5, em CPU) é de um treino que divergiu, o que explica o 18,5 ± 9,6 da Tabela B.7. Refeito em GPU, não divergiu (15,2); isso não foi repetido em CPU.
4. Previsão pontual com c ≤ 20: custo 1,13 contra 1,18 e falhas 0,33 contra 0,7. As demais células dos slides 46 e 47 conferem.
5. RMSE difere menos de 0,03 ciclo e a cobertura menos de 0,005; na grade completa de políticas, o custo relativo ao oráculo chega a diferir 4,3.
