"""传统基线：naive（重复最后观测值）与 seasonal naive（取 24 小时前同一时刻）。

基线在原始流量单位上评估，用来衡量深度模型是否真正学到了东西。
"""
from __future__ import annotations

import numpy as np


def naive_predictions(
    series: np.ndarray, origins: np.ndarray, horizon: int, period: int | None = None
) -> np.ndarray:
    """series: (T, n_det) 原始值；origins: 每条样本第一个预测点的位置。

    period=None -> 复制最后一个观测值；period=288 -> 复制 24 小时前同一时刻的值。
    """
    n_det = series.shape[1]
    out = np.zeros((len(origins), horizon, n_det), dtype=np.float32)
    for i, o in enumerate(origins):
        src = o - 1 if period is None else o - period
        out[i] = series[src]
    return out
