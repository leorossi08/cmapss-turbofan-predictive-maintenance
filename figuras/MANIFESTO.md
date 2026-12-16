# Manifesto das figuras (monografia final enxuta)

Mapeamento das **15 figuras** da versão final da monografia ([`cmapss-turbofan-monografia`](https://github.com/leorossi08/cmapss-turbofan-monografia)): 13 no corpo e 2 no Apêndice C.

## Figuras de dados (7)

Geradas por `python figuras/gerar.py` (saída em `figuras/saida/`) a partir dos dados C-MAPSS e das tabelas e rodadas versionadas em `tcc-writing/tables/` e `results/`. `python figuras/gerar.py --lista` mostra todas as figuras disponíveis. A numeração de `gerar.py` é a da versão longa da monografia, diferente da numeração desta tabela, por isso a coluna "Arquivo no PDF" é a chave entre os dois.

| Figura | Seção | Arquivo no PDF | Origem / Script  |
|---|---|---|---|
| 1.1 | Cap. 1 | `F24_bruto_vs_residuo.png` | `figuras/novas.py` (T50 bruto vs. resíduo do sensor virtual, motor 88 do FD004) |
| 5.1 | Seção 5.2–5.3 | `F23_decomposicao_ganho.png` | `figuras/consistencia.py` (decomposição do ganho da MEWMA: bruto, média do regime, Extra Trees) |
| 5.2 | Seção 5.4 | `F12_deteccao_acumulada.png` | `figuras/deteccao.py` (detecção acumulada após início da falha, FD004, $H = 25$) |
| 5.3 | Seção 5.5 | `F05_carta_controle_residuo_fd004.png` | `figuras/revisao.py --so f05` (carta de controle do T50 no motor 179 do FD004) |
| 5.4 | Seção 5.7 | `F27_conformal_ajustado_cqr.png` | `figuras/consistencia.py` (LightGBM + Mondrian vs. XGBoost ajustado + CQR + histerese, motores 88 e 204) |
| C.1 | Apêndice C.2 | `F18_ganho_ml_vs_media_regime.png` | `figuras/consistencia.py` (ganho dos modelos aprendidos sobre a média do regime) |
| C.2 | Apêndice C.5 | `F04_motor179_queda_ciclo242.png` | `figuras/motor179_queda.py` (sensores do motor 179 do FD004 ao redor do ciclo 242) |

A execução direta da branch `main` (`python -m pdm_cmaps --subset FD004`) também gera em `results/final_method/<subset>/figures/` as figuras operacionais do método final (`fig_residual_control_chart.png`, `fig_rul_trajectories_intervals.png`, `fig_criticality_strategy_tradeoff.png`).

## Diagramas explicativos (8)

Estáticos, mantidos diretamente no repositório [`cmapss-turbofan-monografia`](https://github.com/leorossi08/cmapss-turbofan-monografia) em `explicativos/`:

- **Cap. 2**: Figuras 2.1 (`turbofan-b-motor-em-corte.png`), 2.2 (`atmosfera-e-voo.png`), 2.3 (`dados-a-arquivos-subconjuntos.png`), 2.4 (`rul-joelho-125.png`), 2.5 (`ewma-mewma-visual.png`), 2.6 (`linha-do-tempo-da-falha.png`).
- **Cap. 4**: Figuras 4.1 (`processo-do-trabalho.png`), 4.2 (`injecao-cega-estagios.png`).
