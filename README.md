# ANODET Turbofan

Anomaly detection on NASA N-CMAPSS **DS02** (simulated turbofan engines). Models learn healthy engine behaviour (`W → X_s`) and flag degradation through large residuals.

- **Train / val:** units 5, 10, 18, 20 / 2, 16, all flight class Fc 3, no labels used for fitting
- **Test:** unit 11 (Fc 3, in-domain), unit 15 (Fc 2) and unit 14 (Fc 1) for domain shift
- **Cycle score:** median residual MSE per flight, threshold `tau` from healthy val cycles

## Where is what

| Topic | Notebook |
|---|---|
| Data download, split, scaling | [`data_loader_full.ipynb`](notebooks/data_loader_full.ipynb) |
| Data exploration | [`updated_eda.ipynb`](notebooks/updated_eda.ipynb), [`test_labels_overview.ipynb`](notebooks/test_labels_overview.ipynb) |
| Baseline 1: linear regression | [`01_baseline_linear.ipynb`](notebooks/01_baseline_linear.ipynb) |
| Baseline 2: PCA reconstruction | [`02_baseline_pca.ipynb`](notebooks/02_baseline_pca.ipynb) |
| CNN | [`03_CNN.ipynb`](notebooks/03_CNN.ipynb) |
| CNN tuning (window, kernel/depth, width, dropout, BN, weight decay, smoothing) | [`03b_CNN_tuning.ipynb`](notebooks/03b_CNN_tuning.ipynb) |
| TCN | [`04_TCN.ipynb`](notebooks/04_TCN.ipynb) |
| GRU | [`05_GRU.ipynb`](notebooks/05_GRU.ipynb) |
| Model comparison on the test engines | [`evaluate.ipynb`](notebooks/evaluate.ipynb) |
| Fault isolation (per-sensor residuals, GRU) | [`06_fault_isolation.ipynb`](notebooks/06_fault_isolation.ipynb) |
| Domain shift Fc 1 / Fc 2 and adaptation (tuned CNN) | [`07_domain_shift.ipynb`](notebooks/07_domain_shift.ipynb) |
| Plots for the presentation | [`presentation_plots.ipynb`](notebooks/presentation_plots.ipynb) |

All notebooks are saved with their outputs, so the results can be read without running anything.

Other files:

- [`src/pipeline.py`](src/pipeline.py): shared helpers (data loading, cycle scoring, residual prediction for all model types, saving/loading models)
- [`models/`](models/): saved models with `config.json` (incl. `tau`); [`cnn_tuned/tuning_log.csv`](models/cnn_tuned/tuning_log.csv) holds all tuning runs
- [`presentation/`](presentation/): slides ([`slides.pdf`](presentation/slides.pdf)) and plots
- [`docs/`](docs/): reference material
  - [`turbofan_dataset.pdf`](docs/turbofan_dataset.pdf): N-CMAPSS data descriptor paper (Arias Chao et al.)
  - [`lnw1_pres.pdf`](docs/lnw1_pres.pdf): initial assignment presentation (3 November 2026)
- [`03b_CNN_tuning_run1.ipynb`](notebooks/03b_CNN_tuning_run1.ipynb): first tuning run (kept for reference)
- [`data_loader.ipynb`](notebooks/data_loader.ipynb), [`data_exploration.ipynb`](notebooks/data_exploration.ipynb): early lab notebooks, not part of the final pipeline

## Running (optional)

```bash
uv sync
uv run jupyter lab
```

Run [`data_loader_full.ipynb`](notebooks/data_loader_full.ipynb) first (creates `data/`, which is gitignored). Trained models are already in `models/`.

## AI declaration

We used AI tools (Claude Code) to help with writing and refactoring code, creating plots and polishing the text in the notebooks. The project setup, modelling decisions, experiments and the interpretation of the results are our own, and all generated content was checked by us.
