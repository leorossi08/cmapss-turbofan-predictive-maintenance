# Slides → dados → código

Referência: `Slides apresentação-tcc.pdf` (54 páginas, repositório de documentação). CSVs versionados em `tables/`.

Para refazer as tabelas em `results/tables/` e compará-las com `tables/` (nunca são sobrescritas):

```bash
python -m pdm_cmapss --steps monitoring detection bootstrap injection complementary --seeds 42 7 123
python -m pdm_cmapss --steps benchmark --seeds 42 7 123        # quatro subconjuntos; várias horas
python -m pdm_cmapss.experiments.complementary --studies tables compare
```

`C.` abaixo é `python -m pdm_cmapss.experiments.complementary --studies`.

Situação: **igual** = refeito e idêntico; **parcial** = a maior parte idêntica; **próximo** e **não bateu** = ver a observação (as letras apontam para a seção seguinte). Conferido em 18/12/2026.

| Slide | O que aparece | CSV | Como regenerar | Situação | Observação |
|---|---|---|---|---|---|
| 5 | Os quatro subconjuntos | dados brutos `data/CMaps/` | contagem direta | — | Contagem dos dados; não há o que comparar. |
| 6 | Variação e z de 7 sensores (FD001) | `results/tables/variacao_sensores_fd001.csv` | `C. sensors` | igual aos slides |  |
| 7 | Desvios por modo de falha (HPC × fan) | `assinaturas_modo_falha_eol.csv` | `C. failure_modes` | igual |  |
| 11 | T50 bruto × resíduo; 99,5% da variância | `regime_variance_by_subset.csv` | `--steps monitoring figures` | igual |  |
| 15, 18–25 | Motor 5: z, EWMA, MEWMA, CQR | `data/real/` (repo dos slides) | `--steps monitoring --subsets FD004` + `scripts/` do repo dos slides | — | **Não conferido**: os scripts ficam no repositório dos slides e não foram rodados. |
| 26–28 | Protocolo da injeção cega | (texto) | `experiments/injection/` | — | Só texto. |
| 29, 32 | Poder, atraso, magnitude mínima | `pareado_far_resumo.csv`, `magnitude_minima_detectavel.csv` | `--steps detection` (H = 25, 35 e 50) | igual |  |
| 29 | IC 95% do ganho | `contrastes_ic_principal.csv`, `poder_ic_principal.csv` | `--steps bootstrap` | igual |  |
| 29 | +25 pontos com blocos | `teste_bloco_*.csv` | `C. blocks tables` | igual |  |
| 30 | Média do regime × Extra Trees | `decomposicao_regime_modelo.csv` | `C. decomposition tables` | igual |  |
| 31 | Correção do nível do motor | `poder_ic_{principal,so_t50}.csv`, `contrastes_ic_{principal,so_t50}.csv` | `--steps bootstrap` | igual |  |
| 33 | Motores originais, com correção | `monitoring_repeated_spc{,_mv}_summary.csv` | `--steps monitoring` | igual |  |
| 33 | Motores originais, sem correção | `native_mewma_offset_resumo.csv`, `native_offset_fora_janela_resumo.csv` | `C. native` | igual |  |
| 34 | Motor 179 | `results/complementary/virtual_sensor_residuals_t50_h50.csv` | `--steps figures` | igual | O gerador reproduz o arquivo anterior (diferença na 12ª casa). |
| 35 | Alarme dentro da regra de retirada | `monitoring_repeated_{summary,costs_summary}.csv` | `--steps monitoring` | não bateu | **Não bateu** com o CSV, que é do modelo antigo (A). O texto do slide não foi conferido célula a célula. |
| 39, 42, 52 | Janelas e padronização escolhidas | `hiperparametros_escolhidos.csv`, `data/hiperparametros/` | `C. tables`; nova busca: `experiments.rul.hyperparameter_search` | igual |  |
| 41–42 | RMSE no teste oficial, padrão | `rul_oficial_*.csv` | `--steps benchmark`, depois `C. tables` | igual em CPU | 312 linhas em CPU idênticas. **Não bateu**: parte das redes, refeita em GPU (B). |
| 41–42 | RMSE no teste oficial, ajustado | `rul_ajustado_*.csv` | `--steps benchmark`, depois `C. tables` | parcial | Modelos tabulares idênticos. **Não bateu**: redes (B e C). |
| 40, 43 | Cobertura e largura dos intervalos | `monitoring_repeated_uncertainty_summary.csv` | `--steps monitoring` | igual aos slides | Os números dos slides batem (95%, 88%, ~49). O CSV versionado é do modelo antigo (A). |
| — | Largura na zona crítica, versão Mondrian | `conformal_largura_zona_critica.csv` | `C. interval_width tables` | igual | Idêntico nos quatro subconjuntos, com as versões de `requirements.txt`. |
| 45 | Exemplo do custo (números ilustrativos) | (texto) | `monitoring.alerts.maintenance_cost` | — | Números ilustrativos. |
| 46–47 | Custo com XGBoost ajustado | `results/monitoring_repeated/tables/monitoring_repeated_costs_summary.csv` | `--steps monitoring` | parcial | **Não bateu** uma célula: previsão pontual com c ≤ 20 (D). |
| — | Faixas fixas × CQR no modelo ajustado | `conformal_modelo_ajustado_{resumo,custos}.csv` | `C. conformal` | próximo | **Não bateu** exatamente (E). |

Também há o ablativo sem P15 e epr (`C. exogeneity`), sem CSV versionado: o poder no FD004 repetiu os 88% e 64% publicados. E o limite sintético do MEWMA (`C. native`).

## O que não bateu

| | Onde | Publicado | Refeito | Causa |
|---|---|---|---|---|
| A | Custos, cobertura e largura em `tables/monitoring_repeated_*` | modelo de referência (LightGBM) | XGBoost ajustado com CQR | Os CSVs versionados são do modelo anterior. O LightGBM de referência, refeito, é idêntico a eles. |
| B | RMSE das redes (LSTM, CNN, Transformer) | CPU | diferença de até 3 ciclos no teste padrão e, em geral, até 2 no ajustado | Parte foi refeita em GPU (T4). Oito linhas do ajustado em CPU também diferiram, até 0,9 ciclo. |
| C | Transformer ajustado, FD003, semente 123 | 29,5 (CPU) | 15,2 (GPU) | O treino publicado divergiu, o que explica o 18,5 ± 9,6 da Tabela B.7. Não foi repetido em CPU. |
| D | Previsão pontual, c ≤ 20 (slide 46, Tabela 5.4) | custo 1,18; falhas 0,7 | custo 1,13; falhas 0,33 | Um único motor, o 114, por cerca de um ciclo. Mudando só a semente do modelo, cinco de seis treinos voltam a dar 1,18 (`C. point_seeds`). |
| E | `conformal_modelo_ajustado_*.csv` | versionado | RMSE até 0,03; cobertura até 0,005; custo relativo até 4,3 na grade completa | Causa não investigada. |

## O que não foi testado

- O comando único com todas as etapas, do começo ao fim: elas foram rodadas separadamente.
- A busca de hiperparâmetros completa: só um teste com duas tentativas. Uma nova busca pode escolher outros valores; a execução padrão usa `data/hiperparametros/`. Requer `pip install -e ".[search]"`.
