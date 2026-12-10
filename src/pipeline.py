import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "N-CMAPSS_DS02-006.h5"
MODELS_DIR = PROJECT_ROOT / "models"


def _is_keras_model(model) -> bool:
    """Return True if model is a Keras/TensorFlow model instance."""
    return type(model).__module__.startswith(("keras.", "tensorflow."))


def load_split(
    split: str,
    healthy_only: bool = False,
    scale: bool = True,
    healthy_max_cycle: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load train/val/test parquet, optionally filtering to healthy cycles and scaling."""
    meta = json.loads((PROCESSED_DIR / "metadata.json").read_text(encoding="utf-8"))
    cutoff = int(meta["healthy_max_cycle"] if healthy_max_cycle is None else healthy_max_cycle)
    meta["healthy_max_cycle"] = cutoff
    df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
    if healthy_only:
        df = df[df["cycle"] <= cutoff].reset_index(drop=True)
    if scale:
        scaler = joblib.load(PROCESSED_DIR / "scaler.joblib")
        cols = meta["columns"]["scaler_feature_cols"]
        df[cols] = scaler.transform(df[cols]).astype(np.float32)
    return df, meta


def load_dev_cycle_labels(units: list[int]) -> pd.DataFrame:
    """Health state hs per (unit, cycle) of dev (train/val) units from the raw file. For model selection only, never for fitting."""
    import h5py

    with h5py.File(RAW_PATH, "r") as hdf:
        names = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.asarray(hdf["A_var"]).ravel()]
        A = np.asarray(hdf["A_dev"], dtype=np.int32)
    df = pd.DataFrame(A[:, [names.index(c) for c in ("unit", "cycle", "hs")]], columns=["unit", "cycle", "hs"])
    df = df[df["unit"].isin(units)]
    return df.groupby(["unit", "cycle"], as_index=False)["hs"].min()


def score_cycles(df: pd.DataFrame, residuals: np.ndarray) -> pd.DataFrame:
    """Compute step MSE and take the median per (unit, cycle) into cycle score S_C."""
    step_mse = np.mean(residuals ** 2, axis=1)
    out = pd.DataFrame({"unit": df["unit"].to_numpy(), "cycle": df["cycle"].to_numpy(), "score": step_mse})
    return out.groupby(["unit", "cycle"], sort=True, as_index=False).median()


def save_model_bundle(model_name: str, model, config: dict) -> Path:
    """Save trained model (sklearn .joblib or Keras .keras) and config.json under models/<model_name>/."""
    out_dir = MODELS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if _is_keras_model(model) or config.get("input_mode", "").startswith("tcn_"):
        artifact_file = "model.keras"
        model.save(out_dir / artifact_file)
        (out_dir / "model.joblib").unlink(missing_ok=True)
    else:
        artifact_file = "model.joblib"
        joblib.dump(model, out_dir / artifact_file)
        (out_dir / "model.keras").unlink(missing_ok=True)
    config = {**config, "artifact_file": artifact_file}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


def load_model_bundle(model_dir: Path) -> tuple[object, dict]:
    """Load model and config.json from models/<model_name>/."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    artifact_path = model_dir / config["artifact_file"]
    if artifact_path.suffix == ".keras":
        from tensorflow import keras

        model = keras.models.load_model(artifact_path)
    else:
        model = joblib.load(artifact_path)
    return model, config


def predict_windowed_residuals(model, config: dict, df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Compute row-aligned causal sliding-window residuals per (unit, cycle) for last-step models."""
    window_len = int(config["window_len"])
    input_cols = config.get("features", config.get("input_cols", meta["columns"]["W_names"]))
    target_cols = config.get("targets", config.get("target_cols", meta["columns"]["X_s_names"]))

    x_all = df[input_cols].to_numpy(dtype=np.float32)
    y_all = df[target_cols].to_numpy(dtype=np.float32)
    residuals = np.full((len(df), len(target_cols)), np.nan, dtype=np.float32)

    # Accumulate cycle windows in bounded memory chunks (~131k windows) to limit peak RAM
    max_windows_per_chunk = 131_072
    win_buf, idx_buf, n_buf = [], [], 0

    def _flush() -> None:
        nonlocal win_buf, idx_buf, n_buf
        if not win_buf:
            return
        x_batch = np.concatenate(win_buf, axis=0)
        row_idx = np.concatenate(idx_buf, axis=0)
        preds = model.predict(x_batch, batch_size=4096, verbose=0)
        residuals[row_idx] = y_all[row_idx] - preds
        win_buf, idx_buf, n_buf = [], [], 0

    for idx in df.groupby(["unit", "cycle"], sort=False).indices.values():
        if len(idx) < window_len:
            continue
        windows = sliding_window_view(x_all[idx], window_len, axis=0).transpose(0, 2, 1)
        win_buf.append(windows)
        idx_buf.append(idx[window_len - 1 :])
        n_buf += len(windows)
        if n_buf >= max_windows_per_chunk:
            _flush()

    _flush()
    return residuals


def _predict_chunked_residuals(
    model,
    config: dict,
    df: pd.DataFrame,
    meta: dict,
    overlap: int,
    chunk_len: int,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict row-aligned unpadded residuals per (unit, cycle) using causal chunks."""
    input_cols = config.get("input_cols", meta["columns"]["W_names"])
    target_cols = config.get("target_cols", meta["columns"]["X_s_names"])

    x_all = df[input_cols].to_numpy(dtype=np.float32)
    y_all = df[target_cols].to_numpy(dtype=np.float32)
    residuals = np.full((len(df), len(target_cols)), np.nan, dtype=np.float32)

    chunks, mappings = [], []
    for idx in df.groupby(["unit", "cycle"], sort=False).indices.values():
        n = len(idx)
        if n <= overlap:
            continue
        pos = overlap
        while pos < n:
            ctx_start = pos - overlap
            raw_end = min(n, ctx_start + chunk_len)
            seg = x_all[idx[ctx_start:raw_end]]
            if len(seg) < chunk_len:
                seg = np.pad(seg, ((0, chunk_len - len(seg)), (0, 0)))
            chunks.append(seg)
            mappings.append((idx[pos:raw_end], overlap, raw_end - pos))
            pos = raw_end

    if not chunks:
        return residuals

    preds = model.predict(np.asarray(chunks, dtype=np.float32), batch_size=batch_size, verbose=0)
    for pred_chunk, (row_idx, keep_from, valid_len) in zip(preds, mappings):
        residuals[row_idx] = y_all[row_idx] - pred_chunk[keep_from : keep_from + valid_len]
    return residuals


def predict_tcn_residuals(model, config: dict, df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Predict row-aligned unpadded residuals per (unit, cycle) using causal TCN chunks."""
    chunk_len = int(config.get("infer_chunk_len", 512))
    convs_per_block = int(config.get("convs_per_block", 1))
    rf = 1 + convs_per_block * (int(config["kernel_size"]) - 1) * sum(int(d) for d in config["dilations"])
    overlap = min(rf - 1, chunk_len // 2)
    return _predict_chunked_residuals(model, config, df, meta, overlap=overlap, chunk_len=chunk_len, batch_size=64)


def predict_gru_residuals(model, config: dict, df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Predict row-aligned unpadded residuals per (unit, cycle) using burn-in GRU chunks."""
    chunk_len = int(config.get("infer_chunk_len", 1024))
    overlap = min(int(config.get("infer_overlap", 256)), chunk_len // 2)
    return _predict_chunked_residuals(model, config, df, meta, overlap=overlap, chunk_len=chunk_len, batch_size=32)


def predict_residuals(model, config: dict, df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Compute row-aligned prediction or reconstruction residuals for df."""
    W_names = meta["columns"]["W_names"]
    Xs_names = meta["columns"]["X_s_names"]
    mode = config["input_mode"]
    if mode in ("tcn_regression", "tcn_reconstruction"):
        return predict_tcn_residuals(model, config, df, meta)
    if mode == "gru_regression":
        return predict_gru_residuals(model, config, df, meta)
    if mode == "windowed_regression":
        return predict_windowed_residuals(model, config, df, meta)
    if mode == "reconstruction":
        X = df[W_names + Xs_names].to_numpy(dtype=np.float32)
        return X - model.inverse_transform(model.transform(X))
    X = df[W_names].to_numpy(dtype=np.float32)
    Y = df[Xs_names].to_numpy(dtype=np.float32)
    return Y - model.predict(X)
