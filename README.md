# ANODET Turbofan

Anomaly detection on NASA N-CMAPSS **DS02** (simulated turbofan engines).

## Setup

```bash
uv sync                # Python >= 3.12, deps in pyproject.toml
uv run jupyter lab     # or just open notebooks in your IDE with the .venv kernel
```

Notebooks resolve the project root themselves (work from `notebooks/` or repo root). `data/` is gitignored; `models/` is committed.

## Run order

1. `notebooks/data_loader_full.ipynb` – downloads + preprocesses data (needed for everything below)
2. `01_baseline_linear.ipynb`, `02_baseline_pca.ipynb` – train + save models
3. `evaluate.ipynb` – compare all saved models on test

## Data (`data/processed/`, created by `data_loader_full`)

| File | Content |
|---|---|
| `train.parquet` | units 5, 10, 18, 20, all cycles, no labels |
| `val.parquet` | units 2, 16, no labels |
| `test.parquet` | units 11, 14, 15, with labels (`hs`, `RUL`, `T`) |
| `scaler.joblib` | MinMaxScaler fit on train cycles ≤ 20 (W + X_s) |
| `metadata.json` | column groups (`W_names`, `X_s_names`), split ids, `healthy_max_cycle` |
| `summary_units.csv` | per-unit split, flight class `Fc`, max cycle, rows |

- Raw file `data/raw/N-CMAPSS_DS02-006.h5` is downloaded from figshare with MD5 check.
- Config at the top of the loader: unit splits, `HEALTHY_MAX_CYCLE = 20`, `DOWNSAMPLE_STRIDE` (1 = 1 Hz full; e.g. 10 for faster iteration), `FORCE_DOWNLOAD`.
- Virtual sensors (`X_v`) are excluded. Train/val have no labels, to avoid leakage.
- Domain shift: train/val are all `Fc = 3` (long flights), test covers other flight classes.

## Notebooks

| Notebook | Purpose |
|---|---|
| `data_loader_full.ipynb` | **Main loader.** Download, split, scale, write parquet/metadata. |
| `test_labels_overview.ipynb` | Plots test labels: `RUL`, `hs`, component health modifiers θ, flight duration per `Fc`. |
| `01_baseline_linear.ipynb` | Linear regression `W → X_s`. Fit on healthy train cycles, `tau` = 99th percentile of healthy val cycle scores. Saves to `models/baseline_linear/`. |
| `02_baseline_pca.ipynb` | PCA (5 components) reconstruction of `[W, X_s]`. Same `tau` rule. Saves to `models/baseline_pca/`. |
| `evaluate.ipynb` | Loads every `models/*/` and scores test engines: AUROC, precision, recall, healthy FPR, correlation with fault, and alarm timing vs true fault onset `t_s`. |
| `data_loader.ipynb`, `data_exploration.ipynb` | Older, from the lab: small `data/data.h5` (gdown) loader and EDA. Independent of the pipeline above. |

## Code (`src/pipeline.py`)

Shared helpers used by the baselines and evaluation:

- `load_split(split, healthy_only, scale)` – load a parquet split, optionally only cycles ≤ 20 and scaled
- `score_cycles(df, residuals)` – row MSE → median per `(unit, cycle)` = cycle score `S_C`
- `predict_residuals(model, config, df, meta)` – residuals for `regression` or `reconstruction` models
- `save_model_bundle` / `load_model_bundle` – `models/<name>/model.joblib` + `config.json`

## Adding a model

Fit on `load_split("train", healthy_only=True)`, set `tau` from healthy val cycle scores, then call `save_model_bundle(name, model, config)`. `config` needs `input_mode` (`"regression"` = predict `X_s` from `W`, or `"reconstruction"` = needs `.transform`/`.inverse_transform`) and `tau`. `evaluate.ipynb` picks it up automatically.

## Docs

`docs/` is a Quarto site (notes, dataset/script PDFs, presentation). Build with `quarto render docs`.
