"""Fachada que reexporta os módulos de gráficos (plots_regime, plots_spc, plots_rul, plots_thesis)."""

from __future__ import annotations

from pdm_cmaps.reporting._plot_utils import (
    MIN_SENSOR_R2_FOR_PLOT,
    PALETTE,
    _first_persistent,
    _thesis_style,
    compute_acf,
    save_figure,
)
from pdm_cmaps.reporting.plots_regime import (
    plot_baseline,
    plot_regime_scores,
    plot_sensor_cycle_windows_by_regime,
    plot_sensor_parity_by_channel,
    plot_sensor_parity_grid,
    plot_sensor_r2,
    plot_sensor_variance,
)
from pdm_cmaps.reporting.plots_rul import (
    plot_actual_vs_predicted,
    plot_learning_curves,
    plot_model_r2,
    plot_subset_rul_parity,
)
from pdm_cmaps.reporting.plots_spc import (
    plot_actual_vs_predicted_with_envelope,
    plot_failure_detection,
    plot_geometric_envelope_detection,
    plot_minirocket_feature_filtering,
    plot_signal_filtering_comparison,
    plot_time_series_envelope_detection,
)
from pdm_cmaps.reporting.plots_thesis import (
    FIGURES_DIR,
    TABLES_DIR,
    figure_1_noise_vs_damage,
    figure_2_physical_cascade,
    figure_3_autocorrelation_evidence,
    figure_4_fleet_persistence_tradeoff,
    main,
)

__all__ = [
    "FIGURES_DIR",
    "MIN_SENSOR_R2_FOR_PLOT",
    "PALETTE",
    "TABLES_DIR",
    "_first_persistent",
    "_thesis_style",
    "compute_acf",
    "figure_1_noise_vs_damage",
    "figure_2_physical_cascade",
    "figure_3_autocorrelation_evidence",
    "figure_4_fleet_persistence_tradeoff",
    "main",
    "plot_actual_vs_predicted",
    "plot_actual_vs_predicted_with_envelope",
    "plot_baseline",
    "plot_failure_detection",
    "plot_geometric_envelope_detection",
    "plot_learning_curves",
    "plot_minirocket_feature_filtering",
    "plot_model_r2",
    "plot_regime_scores",
    "plot_sensor_cycle_windows_by_regime",
    "plot_sensor_parity_by_channel",
    "plot_sensor_parity_grid",
    "plot_sensor_r2",
    "plot_sensor_variance",
    "plot_signal_filtering_comparison",
    "plot_subset_rul_parity",
    "plot_time_series_envelope_detection",
    "save_figure",
]

if __name__ == "__main__":
    main()
