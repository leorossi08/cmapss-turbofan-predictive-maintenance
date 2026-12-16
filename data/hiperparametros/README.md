# data/hiperparametros/

Hiperparâmetros escolhidos para cada subconjunto e modelo (busca com Optuna, validação cruzada por motor só nos motores de treino, feita no estudo completo, branch `full-study` do repositório de arquivo).

- `melhores.json`: parâmetros escolhidos (representação global ou por regime, janela, atributos temporais, hiperparâmetros do modelo), RMSE e erro-padrão da validação cruzada.
- `tentativas.csv`: todas as tentativas da busca.

Este repositório **só usa** a escolha pronta: não refaz a busca. Entrada de
`python -m pdm_cmaps.experiments.rul.benchmark_oficial_completo --part tuned` (a pasta padrão é esta).
