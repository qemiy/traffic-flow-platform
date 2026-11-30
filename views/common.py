"""多页平台共享：真实数据加载、缓存、权重推理与文件路径。

所有页面都只读取真实 PEMS04 数据与真实训练权重，不做任何合成回退。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from config import CONFIG, CKPT_DIR, DATA_DIR, FIG_DIR, OUT_DIR
from data_real import MANIFEST_PATH, prepare_real_dataframe
from dataset import build_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET = "PEMS04"
PROGRESS_PATH = OUT_DIR / "logs" / "train_progress.jsonl"
TRAIN_LOG = OUT_DIR / "logs" / "run_real.log"

MODEL_LABELS = {
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "tcn": "TCN",
    "informer": "Informer",
}


def npz_path() -> Path:
    return DATA_DIR / "raw" / f"{DATASET}_data.npz"


def data_token() -> int:
    """手动刷新计数：点“刷新”按钮后 +1，用于绕过缓存重新读盘。"""
    if "data_token" not in st.session_state:
        st.session_state["data_token"] = 0
    return int(st.session_state["data_token"])


def refresh_data() -> None:
    st.session_state["data_token"] = data_token() + 1


def file_version() -> float:
    p = npz_path()
    return p.stat().st_mtime if p.exists() else 0.0


def read_manifest() -> dict:
    import json

    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="正在加载真实 PeMS 数据并构造滑窗 ...")
def load_bundle(version: float, token: int, n_det: int):
    """返回 (宽表, manifest, dataset 字典)。缓存键含文件 mtime 与手动刷新计数。"""
    df, manifest = prepare_real_dataframe(DATASET, n_det)
    data = build_dataset(df, CONFIG)
    return df, manifest, data


def get_bundle():
    return load_bundle(file_version(), data_token(), CONFIG.n_detectors)


def load_metrics() -> dict:
    import json

    path = OUT_DIR / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="正在推理 ...")
def get_predictions(model_name: str, ckpt_mtime: float, version: float, token: int) -> np.ndarray | None:
    """加载真实权重在测试集推理，返回原始单位 (N, horizon, n_det)。"""
    import torch

    from models import build_model
    from train import make_loader, predict, set_seed

    ckpt = CKPT_DIR / f"{model_name}.pt"
    if not ckpt.exists():
        return None
    set_seed(CONFIG.seed)
    device = torch.device("cpu")
    _, _, data = get_bundle()
    te = data["splits"]["test"]
    loader = make_loader(te["x"], te["y"], CONFIG.batch_size, shuffle=False)
    model = build_model(model_name, data["n_features"], data["n_det"], CONFIG).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    pred_scaled = predict(model, loader, device)
    pred = data["scaler"].inverse_transform(
        pred_scaled.reshape(-1, data["n_det"])
    ).reshape(pred_scaled.shape)
    return pred.astype(np.float32)


def ckpt_for(model_name: str) -> Path:
    return CKPT_DIR / f"{model_name}.pt"


def read_progress() -> list[dict]:
    """读取训练实时进度事件（JSONL），跳过写了一半的行。"""
    import json

    if not PROGRESS_PATH.exists():
        return []
    events = []
    for line in PROGRESS_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def log_tail(n: int = 40) -> str:
    if not TRAIN_LOG.exists():
        return ""
    lines = TRAIN_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(lines[-n:])


def in_test_range(df: pd.DataFrame, manifest: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    test = manifest["split_ranges"]["test"]
    return pd.Timestamp(test["start"]), pd.Timestamp(test["end"])
