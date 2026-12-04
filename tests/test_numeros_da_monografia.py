"""Os números citados na monografia saem das tabelas versionadas em `tcc-writing/tables/`.

POR QUE EXISTE: `test_invariantes_tabelas.py` confere que os CSVs não têm valores impossíveis, mas não que eles digam o que o texto diz.
Aqui cada número citado no Capítulo 5 (e nas Seções 4.3 e 5.1) é lido do CSV indicado em `TABELAS.md`, com o mesmo filtro, e comparado
ao valor impresso. A tolerância é meia unidade da última casa impressa: 88,1 aceita de 88,05 a 88,15. Nada é reexecutado aqui:
o plano `tudo` de `scripts/rodar.py` roda este arquivo no fim, depois de regenerar as tabelas, de modo que cada reexecução completa
confere o texto contra os números que ela acabou de produzir.

REGRA: se um caso falha, ou o texto ou a tabela mudou. Descubra qual; não troque o número esperado sem corrigir a monografia (ou o
contrário) no mesmo trabalho. Divergências conhecidas e ainda não resolvidas ficam marcadas com `xfail(strict=True)` e o motivo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import os

import pandas as pd
import pytest

# TCC_TABLES aponta para outra pasta de tabelas (p. ex., a de uma reexecução em outra cópia do repositório); o padrão é a versionada.
TABLES = Path(os.environ.get("TCC_TABLES", Path(__file__).resolve().parent.parent / "tcc-writing" / "tables")).resolve()

# filtros comuns (convenções de TABELAS.md)
INJ = "Subset == 'FD004' and H == 25 and budget == 0.2"   # falso alarme igualado a 0,2 por 100 ciclos, H = 25
CUSTO = "Subset == 'FD004' and Cost_ratio == 10 and Lead == 0"
MEWMA = "MEWMA (13 resíduos, com regime)"
MEWMA_BRUTO = "MEWMA bruto (sem regime)"
T50_SEM_PORTAO = "T50 EWMA (com regime, sem portão)"


@dataclass(frozen=True)
class Caso:
    onde: str          # onde o número aparece no texto
    csv: str
    filtro: str        # DataFrame.query; precisa sobrar exatamente uma linha
    coluna: str
    texto: float       # valor impresso na monografia
    casas: int         # casas decimais impressas
    fator: float = 1.0  # p. ex. 100 quando o texto mostra em % uma fração do CSV
    divergencia: str = ""  # não vazio = divergência conhecida (xfail estrito)


def c(onde, csv, filtro, coluna, texto, casas, **kw) -> Caso:
    return Caso(onde, csv, filtro, coluna, texto, casas, **kw)


def _pd(det, kind="degrau", mag=0.1):
    return f"{INJ} and Detector == '{det}' and kind == '{kind}' and magnitude == {mag}"


CASOS = [
    # --- Seção 4.3 e Apêndice A.5: recuo do deslocamento do motor (oe,r = 0) com seis regimes
    c("4.3 recuo, pares, H=25", "taxa_fallback_deslocamento.csv", "Subset == 'FD004' and H == 25", "pares_com_menos_de_3_ciclos_pct", 22, 0),
    c("4.3 recuo, motores, H=25", "taxa_fallback_deslocamento.csv", "Subset == 'FD004' and H == 25", "motores_com_algum_recuo_pct", 86, 0),
    c("4.3 recuo, pares, H=50", "taxa_fallback_deslocamento.csv", "Subset == 'FD004' and H == 50", "pares_com_menos_de_3_ciclos_pct", 0.7, 1),
    c("4.3 recuo, motores, H=50", "taxa_fallback_deslocamento.csv", "Subset == 'FD004' and H == 50", "motores_com_algum_recuo_pct", 4, 0),
    # --- Seção 5.1 e Tabela 5.1
    c("5.1 regime explica 99,5% do T50", "regime_variance_by_subset.csv", "Subset == 'FD004'", "Between_regime_pct_mean", 99.5, 1),
    *[c(f"Tab 5.1a R² {s}", "sensor_virtual_r2_regime.csv", f"Subset == '{s}'", "r2_dentro_do_regime", v, 2)
      for s, v in {"FD001": 0.35, "FD002": -0.02, "FD003": 0.42, "FD004": 0.44}.items()],
    *[c(f"Tab 5.1a teto {s}", "sensor_virtual_r2_regime.csv", f"Subset == '{s}'", "teto_de_ruido", v, 2)
      for s, v in {"FD001": 0.44, "FD002": 0.25, "FD003": 0.56, "FD004": 0.64}.items()],
    c("5.1 mediana da razão R²/teto 57%", "sensor_virtual_r2_regime.csv", "Subset == 'FD004'", "fracao_do_teto", 57, 0, fator=100),
    *[c(f"Tab 5.1b {s} {var}", "ablativo_exogeneidade_r2.csv", f"Subset == '{s}' and variante == '{var}'", "r2_dentro_regime_mediana", v, 3)
      for (s, var), v in {("FD001", "canonico"): -0.033, ("FD001", "estritamente_externo"): -0.060,
                          ("FD002", "canonico"): -0.119, ("FD002", "estritamente_externo"): -0.166,
                          ("FD003", "canonico"): 0.203, ("FD003", "estritamente_externo"): -0.085,
                          ("FD004", "canonico"): 0.158, ("FD004", "estritamente_externo"): -0.119}.items()],
    *[c(f"Tab 5.1b teto {s}", "ablativo_exogeneidade_r2.csv", f"Subset == '{s}' and variante == 'canonico'", "teto_ruido_mediana", v, 3)
      for s, v in {"FD001": 0.444, "FD002": 0.247, "FD003": 0.540, "FD004": 0.581}.items()],
    c("5.1 R² do T50 no FD004", "ablativo_exogeneidade_r2.csv", "Subset == 'FD004' and variante == 'canonico'", "r2_T50_dentro_regime", 0.246, 3),
    c("5.1 R² do P30 no FD004", "ablativo_exogeneidade_r2.csv", "Subset == 'FD004' and variante == 'canonico'", "r2_P30_dentro_regime", 0.366, 3),
    # --- Tabela 5.2: teste oficial no FD004, referência (janela 15, normalização global)
    *[c(f"Tab 5.2 RMSE {m}", "rul_oficial_resumo.csv", f"Subset == 'FD004' and Config == 'global_w15' and Model == '{m}'", "RMSE_cap_mean", v, 1)
      for m, v in {"XGBoost (+temporal)": 18.0, "XGBoost": 18.0, "LightGBM (+temporal)": 18.2, "LightGBM": 18.2,
                   "Random Forest": 18.7, "CatBoost": 19.6, "MLP": 19.7, "XGBoost (NASA Loss)": 20.0,
                   "PyTorch RNN (LSTM)": 24.5, "PyTorch CNN": 25.0, "Ridge": 25.8, "PyTorch Transformer": 25.8}.items()],
    *[c(f"Tab 5.2 NASA S/N {m}", "rul_oficial_resumo.csv", f"Subset == 'FD004' and Config == 'global_w15' and Model == '{m}'", "Mean_NASA_cap_mean", v, 1)
      for m, v in {"XGBoost (+temporal)": 7.5, "XGBoost (NASA Loss)": 7.2, "PyTorch Transformer": 33.8}.items()],
    c("Tab 5.2 LSTM por regime, 30", "rul_oficial_resumo.csv", "Subset == 'FD004' and Config == 'regime_w30' and Model == 'PyTorch RNN (LSTM)'", "RMSE_cap_mean", 14.4, 1),
    c("Tab 5.2 XGBoost por regime, 30", "rul_oficial_boosting_regime.csv", "Subset == 'FD004' and Config == 'regime_t30' and Model == 'XGBoost (+temporal)'", "RMSE_cap", 15.1, 1),
    c("Tab 5.2 XGBoost NASA por regime, 30", "rul_oficial_boosting_regime.csv", "Subset == 'FD004' and Config == 'regime_t30' and Model == 'XGBoost (NASA Loss) (+temporal)'", "NASA_cap", 3.9, 1),
    # --- Tabela 5.3: redes em quatro configurações
    *[c(f"Tab 5.3 {m} {cfg}", "rul_oficial_resumo.csv", f"Subset == 'FD004' and Config == '{cfg}' and Model == '{m}'", "RMSE_cap_mean", v, 1)
      for (m, cfg), v in {("PyTorch RNN (LSTM)", "ref_w15"): 23.9, ("PyTorch RNN (LSTM)", "global_w30"): 24.5,
                          ("PyTorch RNN (LSTM)", "regime_w15"): 17.9, ("PyTorch CNN", "ref_w15"): 24.1,
                          ("PyTorch CNN", "global_w30"): 23.2, ("PyTorch CNN", "regime_w15"): 18.6,
                          ("PyTorch CNN", "regime_w30"): 20.3, ("PyTorch Transformer", "ref_w15"): 26.0,
                          ("PyTorch Transformer", "global_w30"): 26.4, ("PyTorch Transformer", "regime_w15"): 18.1,
                          ("PyTorch Transformer", "regime_w30"): 17.2}.items()],
    c("Tab 5.3 XGBoost global 5,10,30", "rul_oficial_boosting_regime.csv", "Subset == 'FD004' and Config == 'global_t30' and Model == 'XGBoost (+temporal)'", "RMSE_cap", 18.2, 1),
    c("Tab 5.3 XGBoost por regime 5,10", "rul_oficial_boosting_regime.csv", "Subset == 'FD004' and Config == 'regime_t10' and Model == 'XGBoost (+temporal)'", "RMSE_cap", 17.6, 1),
    c("5.2 LightGBM por regime, 30", "rul_oficial_boosting_regime.csv", "Subset == 'FD004' and Config == 'regime_t30' and Model == 'LightGBM (+temporal)'", "RMSE_cap", 15.5, 1),
    # --- Tabela 5.4: teste oficial com hiperparâmetros e janela escolhidos por validação cruzada
    *[c(f"Tab 5.4 ajustado {m}", "rul_ajustado_vs_padrao.csv", f"Subset == 'FD004' and Model == '{m}'", "Ajustado_RMSE", v, 1)
      for m, v in {"CatBoost": 12.9, "XGBoost (NASA Loss)": 12.9, "PyTorch RNN (LSTM)": 13.1, "XGBoost": 13.3,
                   "MLP": 13.5, "PyTorch Transformer": 13.5}.items()],
    c("Tab 5.4 NASA S/N XGBoost NASA", "rul_ajustado_vs_padrao.csv", "Subset == 'FD004' and Model == 'XGBoost (NASA Loss)'", "Ajustado_NASA_medio", 3.1, 1),
    c("Tab 5.4 NASA S/N LSTM", "rul_ajustado_vs_padrao.csv", "Subset == 'FD004' and Model == 'PyTorch RNN (LSTM)'", "Ajustado_NASA_medio", 4.0, 1),
    # --- Tabela 5.5: motores nativos do FD004 (H = 50, três sementes)
    c("Tab 5.5 EWMA T50 detecção", "monitoring_repeated_spc_summary.csv", "Subset == 'FD004'", "detection_rate_pct_mean", 100.0, 1),
    c("Tab 5.5 EWMA T50 antecedência", "monitoring_repeated_spc_summary.csv", "Subset == 'FD004'", "mean_lead_time_cycles_mean", 52.1, 1),
    c("Tab 5.5 EWMA T50 falso alarme", "monitoring_repeated_spc_summary.csv", "Subset == 'FD004'", "mean_healthy_false_alarm_pct_mean", 0.4, 1),
    c("Tab 5.5 EWMA T50 prematuros", "monitoring_repeated_spc_summary.csv", "Subset == 'FD004'", "premature_alarm_pct_mean", 5.9, 1),
    c("Tab 5.5 MEWMA antecedência", "monitoring_repeated_spc_mv_summary.csv", "Subset == 'FD004'", "mean_lead_time_cycles_mean", 125.6, 1),
    c("Tab 5.5 MEWMA sem correção antecedência", "native_mewma_offset_resumo.csv", "Subset == 'FD004' and engine_offset == False", "mean_lead_time_detected_cycles", 80.3, 1),
    c("Tab 5.5 MEWMA sem correção prematuros", "native_mewma_offset_resumo.csv", "Subset == 'FD004' and engine_offset == False", "premature_alarm_pct", 1.6, 1),
    c("Tab 5.5 T50 sem correção detecção", "native_offset_fora_janela_resumo.csv", "Subset == 'FD004' and Detector == 'T50 EWMA' and Tratamento == 'sem deslocamento'", "detection_rate_pct_mean", 98.4, 1),
    c("Tab 5.5 T50 sem correção antecedência", "native_offset_fora_janela_resumo.csv", "Subset == 'FD004' and Detector == 'T50 EWMA' and Tratamento == 'sem deslocamento'", "mean_lead_time_detected_cycles_mean", 31.3, 1,
      divergencia="o CSV dá 31,8 (média nos motores detectados); 31,3 = 31,8 × 98,4%, ou seja, outra definição. Decidir qual vale e alinhar texto ou tabela"),
    c("Tab 5.5 T50 sem correção falso alarme", "native_offset_fora_janela_resumo.csv", "Subset == 'FD004' and Detector == 'T50 EWMA' and Tratamento == 'sem deslocamento'", "mean_healthy_false_alarm_pct_mean", 2.7, 1),
    c("Tab 5.5 T50 sem correção prematuros", "native_offset_fora_janela_resumo.csv", "Subset == 'FD004' and Detector == 'T50 EWMA' and Tratamento == 'sem deslocamento'", "premature_alarm_pct_mean", 15.1, 1),
    # --- Tabela 5.6: deslocamento estimado dentro e fora da janela
    *[c(f"Tab 5.6 {det} / {trat} / {col}", "native_offset_fora_janela_resumo.csv",
        f"Subset == 'FD004' and Detector == '{det}' and Tratamento == '{trat}'", col, v, k)
      for det, trat, col, v, k in [
          ("T50 EWMA", "deslocamento, janela H", "far_ref_pct_mean", 1.6, 1),
          ("T50 EWMA", "deslocamento, janela H", "early_alarm_pct_mean", 4.8, 1),
          ("T50 EWMA", "deslocamento, janela 25, calibração fora", "mean_lead_time_detected_cycles_mean", 38.5, 1),
          ("T50 EWMA", "deslocamento, janela 25, calibração fora", "far_ref_pct_mean", 0.7, 1),
          ("MEWMA (13 resíduos)", "sem deslocamento", "far_ref_pct_mean", 8.4, 1),
          ("MEWMA (13 resíduos)", "sem deslocamento", "early_alarm_pct_mean", 15.1, 1),
          ("MEWMA (13 resíduos)", "sem deslocamento", "far_ctrl_s1_mean", 0.03, 2),
          ("MEWMA (13 resíduos)", "deslocamento, janela H", "mean_lead_time_detected_cycles_mean", 171.4, 1),
          ("MEWMA (13 resíduos)", "deslocamento, janela H", "far_ref_pct_mean", 62.0, 1),
          ("MEWMA (13 resíduos)", "deslocamento, janela H", "early_alarm_pct_mean", 71.5, 1),
          ("MEWMA (13 resíduos)", "deslocamento, janela H", "far_ctrl_s1_mean", 2.65, 2),
          ("MEWMA (13 resíduos)", "deslocamento, janela 25, calibração fora", "mean_lead_time_detected_cycles_mean", 106.5, 1),
          ("MEWMA (13 resíduos)", "deslocamento, janela 25, calibração fora", "far_ref_pct_mean", 14.1, 1),
          ("MEWMA (13 resíduos)", "deslocamento, janela 25, calibração fora", "early_alarm_pct_mean", 30.1, 1),
      ]],
    # --- Seção 5.3: K-means (K = 2) dos modos de falha, só no treino
    *[c(f"5.3 grupo {modo} {s}", "assinaturas_modo_falha_eol.csv", f"Subset == '{s}' and modo == '{modo}' and sensor == 'T50'", "n_motores", v, 0)
      for (s, modo), v in {("FD004", "HPC"): 148, ("FD004", "Fan"): 101, ("FD003", "HPC"): 56, ("FD003", "Fan"): 44}.items()],
    *[c(f"5.3 antecedência por modo {s} {modo} {det[:5]}", "deteccao_nativa_por_modo.csv",
        f"Subset == '{s}' and modo == '{modo}' and Detector == '{det}'", "antecedencia_mediana", v, 1)
      for (s, modo, det), v in {("FD004", "Fan", "MEWMA (13 sensores, sintético)"): 149.5, ("FD004", "Fan", "T50 EWMA (com regime)"): 67.3,
                                ("FD003", "Fan", "MEWMA (13 sensores, sintético)"): 172.3, ("FD003", "Fan", "T50 EWMA (com regime)"): 54.5,
                                ("FD004", "HPC", "MEWMA (13 sensores, sintético)"): 103.7, ("FD004", "HPC", "T50 EWMA (com regime)"): 35.3,
                                ("FD003", "HPC", "MEWMA (13 sensores, sintético)"): 99.5, ("FD003", "HPC", "T50 EWMA (com regime)"): 45.8}.items()],
    # --- Tabela 5.7 e resumo: poder a falso alarme igualado no FD004
    c("Tab 5.7 / resumo MEWMA com regime 0,10", "pareado_far_resumo.csv", _pd(MEWMA), "power_pct_mean", 88.1, 1),
    c("5.5 / A.6 MEWMA sem regime 0,10", "pareado_far_resumo.csv", _pd(MEWMA_BRUTO), "power_pct_mean", 48.3, 1),
    c("Tab 5.7 T50 sem portão 0,10", "pareado_far_resumo.csv", _pd(T50_SEM_PORTAO), "power_pct_mean", 32, 0),
    c("Tab 5.7 T50 bruto 0,10", "pareado_far_resumo.csv", _pd("T50 bruto (sem regime)"), "power_pct_mean", 14, 0),
    c("Tab 5.7 T50 com portão 0,10", "pareado_far_resumo.csv", _pd("T50 EWMA (com regime)"), "power_pct_mean", 10, 0),
    c("Tab 5.7 MEWMA com regime 0,25", "pareado_far_resumo.csv", _pd(MEWMA, mag=0.25), "power_pct_mean", 100, 0),
    c("Tab 5.7 MEWMA sem regime 0,25", "pareado_far_resumo.csv", _pd(MEWMA_BRUTO, mag=0.25), "power_pct_mean", 100, 0),
    c("Tab 5.7 T50 sem portão 0,25", "pareado_far_resumo.csv", _pd(T50_SEM_PORTAO, mag=0.25), "power_pct_mean", 95, 0),
    c("Tab 5.7 T50 bruto 0,25", "pareado_far_resumo.csv", _pd("T50 bruto (sem regime)", mag=0.25), "power_pct_mean", 14, 0),
    c("Tab 5.7 T50 com portão 0,25", "pareado_far_resumo.csv", _pd("T50 EWMA (com regime)", mag=0.25), "power_pct_mean", 39, 0),
    c("5.5 atraso mediano MEWMA 0,10", "pareado_far_resumo.csv", _pd(MEWMA), "delay_med_mean", 22, 0),
    # --- Tabela 5.13: ganho do regime na MEWMA, com IC de 95%
    *[c(f"Tab 5.13 {arq} {mag} {col}", arq,
        f"Subset == 'FD004' and kind == 'degrau' and magnitude == {mag} and Contraste == 'regime na MEWMA (com - sem)'", col, v, 0)
      for arq, mag, col, v in [
          ("contrastes_ic_principal.csv", 0.1, "diferenca_pp", 40), ("contrastes_ic_principal.csv", 0.1, "ic_lo", 31),
          ("contrastes_ic_principal.csv", 0.1, "ic_hi", 47), ("contrastes_ic_principal.csv", 0.05, "diferenca_pp", 19),
          ("contrastes_ic_principal.csv", 0.05, "ic_lo", 11), ("contrastes_ic_principal.csv", 0.05, "ic_hi", 25),
          ("contrastes_ic_so_t50.csv", 0.1, "diferenca_pp", 12), ("contrastes_ic_so_t50.csv", 0.1, "ic_lo", 7),
          ("contrastes_ic_so_t50.csv", 0.1, "ic_hi", 19), ("contrastes_ic_so_t50.csv", 0.05, "diferenca_pp", 7),
          ("contrastes_ic_so_t50.csv", 0.05, "ic_lo", 3), ("contrastes_ic_so_t50.csv", 0.05, "ic_hi", 13),
      ]],
    c("Tab 5.13 só T50, com regime 0,10", "poder_ic_so_t50.csv", f"Subset == 'FD004' and kind == 'degrau' and magnitude == 0.1 and Detector == '{MEWMA}'", "poder_pct", 50, 0),
    c("Tab 5.13 só T50, sem regime 0,10", "poder_ic_so_t50.csv", f"Subset == 'FD004' and kind == 'degrau' and magnitude == 0.1 and Detector == '{MEWMA_BRUTO}'", "poder_pct", 38, 0),
    c("Tab 5.13 com regime 0,05", "poder_ic_principal.csv", f"Subset == 'FD004' and kind == 'degrau' and magnitude == 0.05 and Detector == '{MEWMA}'", "poder_pct", 41, 0),
    c("Tab 5.13 sem regime 0,05", "poder_ic_principal.csv", f"Subset == 'FD004' and kind == 'degrau' and magnitude == 0.05 and Detector == '{MEWMA_BRUTO}'", "poder_pct", 22, 0),
    # --- Tabela 5.8: MEWMA × EWMA do módulo × EWMA clássica × Isolation Forest
    *[c(f"Tab 5.8 {det[:20]} {kind} {mag}", "detectores_comparacao.csv",
        f"Subset == 'FD004' and Detector == '{det}' and kind == '{kind}' and magnitude == {mag}", "power_pct_mean", v, 1)
      for det, vals in {
          MEWMA: (41.2, 88.1, 100.0, 38.4, 81.6, 100.0),
          T50_SEM_PORTAO: (16.7, 32.5, 94.9, 16.4, 27.7, 90.4),
          "T50 EWMA clássica (com sinal, com regime)": (31.4, 60.2, 99.7, 30.5, 53.4, 99.7),
          "Isolation Forest (13 resíduos, com regime)": (20.1, 32.5, 98.9, 18.9, 27.7, 96.3),
      }.items()
      for (kind, mag), v in zip([("degrau", 0.05), ("degrau", 0.1), ("degrau", 0.25), ("rampa", 0.05), ("rampa", 0.1), ("rampa", 0.25)], vals)],
    # --- Tabela 5.9: diferenças pareadas, IC 95% e p de Holm
    *[c(f"Tab 5.9 {ct[:30]} {kind} {mag} {col}", "contrastes_ic_extras.csv",
        f"Subset == 'FD004' and Contraste == '{ct}' and kind == '{kind}' and magnitude == {mag}", col, v, k)
      for ct, kind, mag, col, v, k in [
          ("MEWMA com regime - EWMA clássica com sinal", "degrau", 0.05, "diferenca_pp", 9.9, 1),
          ("MEWMA com regime - EWMA clássica com sinal", "degrau", 0.05, "p_holm", 0.059, 3),
          ("MEWMA com regime - EWMA clássica com sinal", "degrau", 0.1, "diferenca_pp", 28.0, 1),
          ("MEWMA com regime - EWMA clássica com sinal", "degrau", 0.1, "ic_lo", 19.2, 1),
          ("MEWMA com regime - EWMA clássica com sinal", "degrau", 0.1, "ic_hi", 32.5, 1),
          ("MEWMA com regime - EWMA clássica com sinal", "rampa", 0.1, "diferenca_pp", 28.2, 1),
          ("MEWMA com regime - Isolation Forest", "degrau", 0.05, "diferenca_pp", 21.2, 1),
          ("MEWMA com regime - Isolation Forest", "degrau", 0.1, "diferenca_pp", 55.6, 1),
          ("MEWMA com regime - Isolation Forest", "rampa", 0.1, "diferenca_pp", 54.0, 1),
          ("EWMA clássica com sinal - EWMA do módulo (T50 sem portão)", "degrau", 0.1, "diferenca_pp", 27.7, 1),
          ("EWMA clássica com sinal - EWMA do módulo (T50 sem portão)", "rampa", 0.1, "diferenca_pp", 25.7, 1),
          ("EWMA clássica com sinal - EWMA do módulo (T50 sem portão)", "variancia", 0.5, "diferenca_pp", -23.2, 1),
          ("EWMA clássica com sinal - EWMA do módulo (T50 sem portão)", "vies_sensor", 1.0, "diferenca_pp", 0.6, 1),
          ("EWMA clássica com sinal - EWMA do módulo (T50 sem portão)", "vies_sensor", 1.0, "p_holm", 0.757, 3),
      ]],
    # --- Tabela 5.10: detectores multivariados com memória
    *[c(f"Tab 5.10 {det[:20]} {kind} {mag}", "detectores_memoria_comparacao.csv",
        f"Subset == 'FD004' and Detector == '{det}' and kind == '{kind}' and magnitude == {mag}", "power_pct_mean", v, 1)
      for det, vals in {
          MEWMA: (41.2, 88.1, 81.6, 39.5, 94.1),
          "PCA-T²/SPE (EWMA)": (35.6, 78.0, 71.5, 46.9, 85.6),
          "Isolation Forest (EWMA)": (28.0, 50.3, 44.6, 94.6, 37.6),
          "Isolation Forest (pontual)": (20.1, 32.5, 27.7, 46.6, 21.2),
      }.items()
      for (kind, mag), v in zip([("degrau", 0.05), ("degrau", 0.1), ("rampa", 0.1), ("variancia", 0.5), ("vies_sensor", 1.0)], vals)],
    # --- Tabela 5.12: decomposição do ganho (sensores brutos, média do regime, Extra Trees)
    c("Tab 5.12 média do regime 0,10", "decomposicao_regime_modelo.csv",
      "Subset == 'FD004' and H == 25 and budget == 0.2 and kind == 'degrau' and magnitude == 0.1 and Estimator == 'Média do regime (sem ML)' and Detector == 'MEWMA (13 resíduos)'", "power_pct_mean", 76, 0),
    c("Tab 5.12 Extra Trees 0,10", "decomposicao_regime_modelo.csv",
      "Subset == 'FD004' and H == 25 and budget == 0.2 and kind == 'degrau' and magnitude == 0.1 and Estimator == 'Extra Trees (padrão)' and Detector == 'MEWMA (13 resíduos)'", "power_pct_mean", 88, 0),
    c("Tab 5.12 média do regime 0,05", "decomposicao_regime_modelo.csv",
      "Subset == 'FD004' and H == 25 and budget == 0.2 and kind == 'degrau' and magnitude == 0.05 and Estimator == 'Média do regime (sem ML)' and Detector == 'MEWMA (13 resíduos)'", "power_pct_mean", 34, 0),
    c("Tab 5.12 Extra Trees 0,05", "decomposicao_regime_modelo.csv",
      "Subset == 'FD004' and H == 25 and budget == 0.2 and kind == 'degrau' and magnitude == 0.05 and Estimator == 'Extra Trees (padrão)' and Detector == 'MEWMA (13 resíduos)'", "power_pct_mean", 41, 0),
    # --- Seção 5.5: exogeneidade estrita (sem P15 e epr) e assinatura por modo
    *[c(f"5.5 exogeneidade {s} {var} {kind}", "ablativo_exogeneidade_poder.csv",
        f"Subset == '{s}' and variante == '{var}' and kind == '{kind}' and magnitude == 0.1", "power_pct_mean", v, 1)
      for (s, var, kind), v in {("FD004", "canonico", "degrau"): 88.1, ("FD004", "estritamente_externo", "degrau"): 64.1,
                                ("FD004", "canonico", "rampa"): 81.6, ("FD004", "estritamente_externo", "rampa"): 56.5,
                                ("FD002", "canonico", "degrau"): 79.9, ("FD002", "estritamente_externo", "degrau"): 83.0,
                                ("FD002", "canonico", "rampa"): 74.7, ("FD002", "estritamente_externo", "rampa"): 76.4}.items()],
    *[c(f"5.5 assinatura {s} {ass} {det[:5]} {mag}", "injecao_assinatura_por_modo.csv",
        f"Subset == '{s}' and assinatura == '{ass}' and Detector == '{det}' and magnitude == {mag}", "power_pct_mean", v, 1)
      for (s, ass, det, mag), v in {("FD004", "Fan", MEWMA, 0.1): 100.0, ("FD004", "media", MEWMA, 0.1): 87.6,
                                    ("FD004", "HPC", MEWMA, 0.1): 78.0, ("FD004", "Fan", MEWMA, 0.05): 68.6,
                                    ("FD004", "media", MEWMA, 0.05): 42.9, ("FD004", "HPC", MEWMA, 0.05): 34.2,
                                    ("FD003", "Fan", MEWMA, 0.05): 99.3, ("FD003", "media", MEWMA, 0.05): 66.4,
                                    ("FD003", "HPC", MEWMA, 0.05): 43.9, ("FD004", "Fan", T50_SEM_PORTAO, 0.1): 38.7,
                                    ("FD004", "media", T50_SEM_PORTAO, 0.1): 36.2, ("FD004", "HPC", T50_SEM_PORTAO, 0.1): 35.0}.items()],
    # --- Seção 5.7 e Tabela B.14: camada conformal do modelo de referência (LightGBM +temporal)
    c("5.7 cobertura geral", "monitoring_repeated_uncertainty_summary.csv", "Subset == 'FD004'", "coverage_mean", 0.92, 2),
    c("5.7 cobertura no fim de vida", "monitoring_repeated_uncertainty_summary.csv", "Subset == 'FD004'", "coverage_critical_zone_mean", 0.92, 2),
    c("5.7 largura média", "monitoring_repeated_uncertainty_summary.csv", "Subset == 'FD004'", "mean_width_mean", 46.4, 1),
    c("5.7 P10 da cobertura por motor", "monitoring_repeated_uncertainty_summary.csv", "Subset == 'FD004'", "Per_engine_coverage_p10_mean", 0.75, 2),
    c("5.7 RMSE no holdout", "monitoring_repeated_uncertainty_summary.csv", "Subset == 'FD004'", "RMSE_mean", 16.3, 1),
    # --- Tabela 5.14: camada conformal e estabilidade de alerta (estratégia do limite inferior)
    *[c(f"Tab 5.14 {m} / {met} / {col}", "conformal_modelo_ajustado_resumo.csv",
        f"Subset == 'FD004' and Model == '{m}' and Conformal_method == '{met}' and Strategy == 'interval'", col, v, k)
      for m, met, vals in [
          ("LightGBM (ref.)", "Mondrian 3 tercis", (16.3, 0.92, 0.92, 65.6, 0.75, 14.1, 5.6, 10.4, 0.001)),
          ("LightGBM (ref.)", "CQR + histerese", (16.3, 0.95, 0.85, 106.4, 0.83, 9.9, 3.5, 0.2, 0.000)),
          ("XGBoost (ajustado)", "Mondrian 3 tercis", (12.8, 0.92, 0.96, 51.2, 0.78, 8.4, 2.7, 12.5, 0.001)),
          ("XGBoost (ajustado)", "CQR contínuo", (12.8, 0.95, 0.88, 50.1, 0.86, 5.3, 1.2, 0.0, 0.000)),
          ("XGBoost (ajustado)", "CQR + histerese", (12.8, 0.95, 0.88, 50.1, 0.86, 3.7, 0.3, 0.0, 0.000)),
          ("CatBoost (ajustado)", "Mondrian 3 tercis", (13.1, 0.92, 0.95, 53.0, 0.77, 8.5, 2.7, 11.5, 0.009)),
          ("CatBoost (ajustado)", "CQR contínuo", (13.1, 0.92, 0.90, 33.2, 0.78, 6.4, 1.7, 0.1, 0.000)),
          ("CatBoost (ajustado)", "CQR + histerese", (13.1, 0.92, 0.90, 33.2, 0.78, 4.4, 0.7, 0.1, 0.000)),
      ]
      for (col, k), v in zip([("RMSE_mean", 1), ("coverage_mean", 2), ("coverage_critical_zone_mean", 2),
                              ("mean_width_critical_zone_mean", 1), ("Per_engine_coverage_p10_mean", 2),
                              ("Transitions_per_engine_mean", 1), ("Reversals_per_engine_mean", 1),
                              ("Lower_jumps_ge15_per_engine_mean", 1), ("Missed_critical_rate_mean", 3)], vals)],
    # --- Tabela 5.15 e Seção 5.8: custo relativo ao oráculo (LightGBM +temporal, ρ = 10, sem prazo de logística)
    *[c(f"Tab 5.15 {st} c<={cc}", "monitoring_repeated_costs_summary.csv",
        f"{CUSTO} and Policy == 'critical<={cc}' and Strategy == '{st}'", "Relative_to_oracle_mean", v, 2)
      for (st, cc), v in {("point", 10): 3.80, ("point", 20): 1.13, ("interval", 10): 1.17, ("interval", 20): 1.23,
                          ("interval+anomaly", 10): 1.20, ("interval+anomaly", 20): 1.27,
                          ("interval+anomaly_mv", 10): 1.22, ("interval+anomaly_mv", 20): 1.36}.items()],
    c("5.8 limite inferior, c<=15", "monitoring_repeated_costs_summary.csv", f"{CUSTO} and Policy == 'critical<=15' and Strategy == 'interval'", "Relative_to_oracle_mean", 1.20, 2),
]


@pytest.mark.parametrize(
    "caso",
    [pytest.param(k, id=k.onde, marks=pytest.mark.xfail(strict=True, reason=k.divergencia)) if k.divergencia else pytest.param(k, id=k.onde)
     for k in CASOS],
)
def test_numero_da_monografia_bate_com_a_tabela(caso: Caso):
    d = pd.read_csv(TABLES / caso.csv)
    linhas = d.query(caso.filtro)
    assert len(linhas) == 1, f"{caso.csv}: o filtro deixou {len(linhas)} linhas (esperado 1): {caso.filtro}"
    valor = float(linhas[caso.coluna].iloc[0]) * caso.fator
    tol = 0.5 * 10 ** (-caso.casas) + 1e-9
    assert abs(valor - caso.texto) <= tol, f"{caso.onde}: texto {caso.texto}, tabela {valor:.4f} ({caso.csv}, {caso.coluna})"


def test_ganhos_citados_sao_coerentes_com_os_poderes():
    """Resumo e Seção 5.5: +40 pontos (88 contra 48) e, sem P15/epr, +16 sobre a MEWMA sem regime; Tabela 5.12: 28 + 12 pontos."""
    p = pd.read_csv(TABLES / "pareado_far_resumo.csv").query(f"{INJ} and kind == 'degrau' and magnitude == 0.1").set_index("Detector")["power_pct_mean"]
    assert round(p[MEWMA] - p[MEWMA_BRUTO]) == 40
    sem_p15 = pd.read_csv(TABLES / "ablativo_exogeneidade_poder.csv").query(
        "Subset == 'FD004' and variante == 'estritamente_externo' and kind == 'degrau' and magnitude == 0.1")["power_pct_mean"].item()
    assert round(sem_p15 - p[MEWMA_BRUTO]) == 16 and round(p[MEWMA] - sem_p15) == 24
    dec = pd.read_csv(TABLES / "decomposicao_regime_modelo.csv").query(
        "Subset == 'FD004' and H == 25 and budget == 0.2 and kind == 'degrau' and magnitude == 0.1 and Detector == 'MEWMA (13 resíduos)'"
    ).set_index("Estimator")["power_pct_mean"]
    assert round(dec["Média do regime (sem ML)"] - p[MEWMA_BRUTO]) == 28
    assert round(dec["Extra Trees (padrão)"] - dec["Média do regime (sem ML)"]) == 12
