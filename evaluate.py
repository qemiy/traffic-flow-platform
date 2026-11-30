"""评估指标与可视化。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 注册仓库内置中文字体，确保云端（Linux，无系统中文字体）也能正常渲染
from pathlib import Path as _Path

from matplotlib import font_manager as _font_manager

_FONT_FILE = _Path(__file__).resolve().parent / "assets" / "fonts" / "NotoSansSC-Regular.otf"
if _FONT_FILE.exists():
    try:
        _font_manager.fontManager.addfont(str(_FONT_FILE))
    except Exception:
        pass

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei",
    "Noto Sans SC", "Noto Sans CJK SC", "Noto Sans CJK JP",
    "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

MODEL_LABELS = {
    "naive": "Naive (Last Value)",
    "seasonal_naive": "Seasonal Naive (24h Prior)",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "tcn": "TCN",
    "informer": "Informer",
}


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mask = y_true > 1.0
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100) if mask.any() else float("nan")
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "MAPE(%)": round(mape, 2)}


def per_horizon_mae(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    return [round(float(np.mean(np.abs(y_pred[:, h] - y_true[:, h]))), 3) for h in range(y_true.shape[1])]


def per_detector_mae(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    return [round(float(np.mean(np.abs(y_pred[:, :, d] - y_true[:, :, d]))), 3)
            for d in range(y_true.shape[2])]


def per_period_metrics(y_true: np.ndarray, y_pred: np.ndarray, times: np.ndarray) -> dict:
    """按目标时刻是否处于工作日高峰（7-9 点、17-19 点）分组统计误差。"""
    ts = pd.to_datetime(times.reshape(-1))
    is_peak = _is_peak_mask(ts).reshape(y_true.shape[0], y_true.shape[1])

    err = np.abs(y_pred - y_true)
    peak_mae = float(err[is_peak].mean()) if is_peak.any() else float("nan")
    off_mae = float(err[~is_peak].mean()) if (~is_peak).any() else float("nan")
    return {"peak_MAE": round(peak_mae, 3), "offpeak_MAE": round(off_mae, 3)}


def _is_peak_mask(ts: pd.DatetimeIndex) -> np.ndarray:
    hours = ts.hour.to_numpy()
    weekdays = ts.dayofweek.to_numpy()
    return (weekdays < 5) & (((hours >= 7) & (hours < 9)) | ((hours >= 17) & (hours < 19)))


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def plot_model_comparison(results: dict, path: Path) -> None:
    names = list(results.keys())
    labels = [MODEL_LABELS.get(n, n) for n in names]
    mae = [results[n]["MAE"] for n in names]
    rmse = [results[n]["RMSE"] for n in names]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.2))
    b1 = ax.bar(x - w / 2, mae, w, label="MAE", color="#5b8def")
    b2 = ax.bar(x + w / 2, rmse, w, label="RMSE", color="#f0a35e")
    ax.bar_label(b1, fmt="%.1f", fontsize=8)
    ax.bar_label(b2, fmt="%.1f", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("误差（辆/5 分钟）")
    ax.set_title("各模型测试集误差对比")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_error_by_horizon(curves: dict, step_minutes: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, values in curves.items():
        ax.plot(np.arange(1, len(values) + 1) * step_minutes, values, marker="o",
                label=MODEL_LABELS.get(name, name), linewidth=1.8)
    ax.set_xlabel("预测步长（分钟）")
    ax.set_ylabel("MAE（辆/5 分钟）")
    ax.set_title("误差随预测步长的变化")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_detector(names: list[str], values: list[float], model_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(names, values, color="#6fbf9b")
    ax.bar_label(ax.containers[0], fmt="%.1f", fontsize=8)
    ax.set_ylabel("MAE（辆/5 分钟）")
    ax.set_title(f"{MODEL_LABELS.get(model_name, model_name)} 各检测器误差")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_predictions(
    times: np.ndarray,
    y_true: np.ndarray,
    preds: dict,
    detector_name: str,
    path: Path,
) -> None:
    """画某个检测器一整天的真实值 vs 各模型预测值。"""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(times, y_true, label="真实值", color="#333333", linewidth=1.6)
    colors = ["#e3735e", "#5b8def", "#7b61c9", "#3aa17e"]
    for (name, pred), color in zip(preds.items(), colors):
        ax.plot(times, pred, label=MODEL_LABELS.get(name, name), linewidth=1.4, alpha=0.9, color=color)
    ax.set_xlabel("时间")
    ax.set_ylabel("车流量（辆/5 分钟）")
    ax.set_title(f"测试集预测曲线（{detector_name}）")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss_curves(histories: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, h in histories.items():
        axes[0].plot(h["train_loss"], label=MODEL_LABELS.get(name, name))
        axes[1].plot(h["val_mae"], label=MODEL_LABELS.get(name, name))
    axes[0].set_title("训练集 MSE 损失")
    axes[1].set_title("验证集 MAE")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
