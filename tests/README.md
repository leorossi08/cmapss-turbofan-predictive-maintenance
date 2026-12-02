# tests/

Um arquivo por camada do pacote, espelhando `src/pdm_cmaps/`. Rodar: `make test` ou `python -m pytest` (os testes marcados `slow` ficam de fora por padrão; configuração em `pyproject.toml`).

| Arquivo | Camada coberta | O que garante |
|---|---|---|
| `test_domain.py` | `domain/` | alvo de RUL limitado, métricas e o NASA score (penaliza mais o erro tardio), esquema dos dados |
| `test_data.py` | `data/` | leitura do C-MAPSS, divisão por motor **sem vazamento**, atributos temporais causais |
| `test_detection_regime.py` | `detection/regime.py` | regimes: ordenação dos centroides, margens, decomposição de variância |
| `test_detection_spc.py` | `detection/spc.py`, `multivariate.py` | persistência de alarmes (k ciclos), envelope por regime, MEWMA |
| `test_virtual_sensor.py` | `detection/virtual_sensor*.py` | sensor virtual estritamente exógeno, R², deslocamento por motor (*engine offset*) |
| `test_modeling.py` | `modeling/` | pool de modelos, validação cruzada agrupada por motor, MiniRocket causal, redes PyTorch |
| `test_analysis.py` | `analysis/` | testes de hipótese, diagnósticos, importância de atributos |
| `test_monitoring.py` | `monitoring/` | cobertura conformal, criticidade, alertas causais, custo, mensagens só com números dos fatos |
| `test_experiments.py` | `experiments/` | injeção cega e pareada de falhas, alarmes causais, bootstrap de poder, janela saudável |
| `test_reporting.py` | `reporting/` | as figuras são geradas sem erro e seguem o estilo |
| `test_benchmark_estatistica.py` | `experiments/benchmark_repeated.py` | junção das raias sem duplicata e teste pareado por motor (média sobre sementes) |
| `test_determinismo_redes.py` | `modeling/determinism.py` | as redes PyTorch e o MiniRocket repetem bit a bit com a mesma semente, e o número de threads não muda o resultado |
| `test_mewma_calibracao.py` | `experiments/mewma_calibracao_sintetica.py` | limite sintético da MEWMA: reproduz o erro de estimar o deslocamento |
| `test_protocolo.py` | `protocol.py` | os padrões das classes e dos `argparse` do código coincidem com o protocolo congelado (sementes, janelas, divisão por motor) |
| `test_scripts.py` | `scripts/rodar.py` | tentativas, retomada, dependências entre raias, pool, cancelamento em falha, `--dry-run` e os planos reais bem formados |
| `test_pipeline_cli.py` | `pipeline/`, `cli/` | configuração padrão, argumentos da linha de comando, instanciação do pipeline, progresso com estimativa de tempo (`progress.py`) no `main()`, no `StudyRunner` e nas fases do pipeline |
| `test_invariantes_tabelas.py` | `tcc-writing/tables/` | os CSVs versionados da monografia não têm valores impossíveis (porcentagem fora de 0 a 100, p-valor fora de 0 a 1, R² > 1), têm todos os subconjuntos e sementes, o número de linhas esperado e um rótulo em `docs/protocolo-primario.md`. Se falhar, investigue o dado, não afrouxe o limite |
| `test_numeros_da_monografia.py` | `tcc-writing/tables/` × texto | cada número citado nas Seções 4.3 e 5.1 a 5.8 (Tabelas 5.1 a 5.15) é lido do CSV indicado em `TABELAS.md` e bate com o valor impresso, com tolerância de meia unidade da última casa. Divergências conhecidas ficam como `xfail(strict=True)` com o motivo |
| `test_recalculo_dos_numeros.py` | `monitoring/layer.py`, `detection/regime.py`, `experiments/estudos_complementares.py` | marcado `slow`: recalcula do dado bruto, com o código, a variância explicada pelo regime (99,5%), o recuo do deslocamento (22%/86%), os grupos do K-means de modos (148/101 e 56/44) e a silhueta 0,997 com K = 6 (~15 s no total; `pytest -m slow`) |
| `test_mecanica_do_protocolo.py` | `experiments/fault_*`, `detection/`, `modeling/gbdt.py`, `monitoring/uncertainty.py` | detalhes do Capítulo 4: rampa em 40 ciclos, viés só no T50, rampa de um regime, t0 = H + 10, 6 controles e 2 réplicas, série saudável com RUL ≥ 125, limites do sorteio de falhas, partida da EWMA, parâmetros da MEWMA, Extra Trees 60/12, perda NASA limitada a ±30, intervalo em [0, 125] |
| `test_dados_reais.py` | `data/CMaps/` e `data/splits.py` | os arquivos têm os motores e linhas da Tabela 4.1, e `split_engine_units` reproduz, motor a motor, a divisão congelada das sementes 42, 7 e 123 (`tests/dados/divisao_por_motor.csv`; motores 88 e 15 do FD004 no holdout da 42) |

`factories.py` guarda os construtores de dados sintéticos usados por mais de um arquivo (`sample_frame`, `make_synthetic_cmapss`, `_toy_timeline`); os usados por um arquivo só ficam no próprio arquivo. `conftest.py` registra os marcadores do pytest.

Nomes `test_todoN_*` vêm de uma lista de tarefas antiga; mantenha os nomes (há referências em notas).
