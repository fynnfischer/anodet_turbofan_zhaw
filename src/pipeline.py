import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def load_split(split: str, healthy_only: bool = False, scale: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load train/val/test parquet, optionally filtering to healthy cycles (<= 20) and scaling."""
    meta = json.loads((PROCESSED_DIR / "metadata.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
    if healthy_only:
        df = df[df["cycle"] <= meta["healthy_max_cycle"]].reset_index(drop=True)
    if scale:
        scaler = joblib.load(PROCESSED_DIR / "scaler.joblib")
        cols = meta["columns"]["scaler_feature_cols"]
        df[cols] = scaler.transform(df[cols]).astype(np.float32)
    return df, meta


def score_cycles(df: pd.DataFrame, residuals: np.ndarray) -> pd.DataFrame:
    """Compute step MSE and take the median per (unit, cycle) into cycle score S_C."""
    step_mse = np.mean(residuals ** 2, axis=1)
    out = pd.DataFrame({"unit": df["unit"].to_numpy(), "cycle": df["cycle"].to_numpy(), "score": step_mse})
    return out.groupby(["unit", "cycle"], sort=True, as_index=False).median()


def save_model_bundle(model_name: str, model, config: dict) -> Path:
    """Save trained sklearn model and config.json under models/<model_name>/."""
    out_dir = MODELS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    config = {**config, "artifact_file": "model.joblib"}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


def load_model_bundle(model_dir: Path) -> tuple[object, dict]:
    """Load model and config.json from models/<model_name>/."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = joblib.load(model_dir / config["artifact_file"])
    return model, config


def predict_residuals(model, config: dict, df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Compute row-aligned prediction or reconstruction residuals for df."""
    W_names = meta["columns"]["W_names"]
    Xs_names = meta["columns"]["X_s_names"]
    if config["input_mode"] == "reconstruction":
        X = df[W_names + Xs_names].to_numpy(dtype=np.float32)
        return X - model.inverse_transform(model.transform(X))
    X = df[W_names].to_numpy(dtype=np.float32)
    Y = df[Xs_names].to_numpy(dtype=np.float32)
    return Y - model.predict(X)
