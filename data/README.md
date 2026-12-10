# NASA C-MAPSS Turbofan Degradation Dataset

Raw data of the **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** set.

## 1. Source and citation
- **Authors:** Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008).
- **Publication:** *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. IEEE International Conference on Prognostics and Health Management.
- **Origin:** NASA Ames Prognostics Data Repository.

## 2. Files
Space-delimited text tables in `CMaps/`:

| File | Description | Train engines | Test engines | Flight conditions | Fault modes |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `train_FD001.txt` / `test_FD001.txt` | Single regime | 100 | 100 | 1 (sea level) | 1 (HPC) |
| `train_FD002.txt` / `test_FD002.txt` | Multiple regimes | 260 | 259 | 6 | 1 (HPC) |
| `train_FD003.txt` / `test_FD003.txt` | Single regime | 100 | 100 | 1 (sea level) | 2 (HPC + Fan) |
| `train_FD004.txt` / `test_FD004.txt` | **Main, most complex subset** | 249 | 248 | 6 | 2 (HPC + Fan) |
| `RUL_FD001.txt` ... `RUL_FD004.txt` | True RUL at the end of each test trajectory | - | - | - | - |

## 3. Columns
1. `unit_id`: engine (turbofan) ID.
2. `cycle`: operating flight cycle.
3. `setting_1`: altitude (0 to 42,000 ft).
4. `setting_2`: flight Mach number (0.00 to 0.84).
5. `setting_3`: throttle resolver angle (TRA: 60° to 100°).
6. `sensor_1` to `sensor_21`: 21 sensor channels (temperatures, pressures, shaft speeds, fuel flow, bypass ratio). The code gives them physical names (`T2`, `T24`, `T30`, `T50`, ...); `T50` (LPT outlet temperature) is `sensor_4`.

Temperatures in degrees Rankine (°R), pressures in psia. `T2` and `P2` are set by the flight condition (standard atmosphere + Mach), so they work as exogenous inputs and not as wear signals.

> [!NOTE]
> In **FD004** the 6 operating regimes hide the mechanical degradation: the regime explains ~99.5% of the raw T50 variance. The method removes the regime (K-means on the settings + a per-regime healthy baseline) before any health estimate.
