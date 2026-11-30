"""特征工程：时间周期特征。

流量序列本身由滑窗提供滞后信息，这里补充模型难以自己学到的
日历特征：小时的 sin/cos 编码、星期的 sin/cos 编码、是否周末。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIME_FEATURE_NAMES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]


def build_time_features(index: pd.DatetimeIndex) -> np.ndarray:
    """为每个时间戳生成 5 维日历特征，取值均在 [-1, 1] 内，无需再标准化。"""
    hour = index.hour + index.minute / 60.0
    dow = index.dayofweek.astype(float)
    feats = np.column_stack([
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        (dow >= 5).astype(float),
    ])
    return feats.astype(np.float32)


def build_feature_frame(
    df: pd.DataFrame, add_time_features: bool = True
) -> tuple[np.ndarray, list[str], int]:
    """把清洗后的宽表转成模型输入矩阵 (T, C)。

    前 n_det 列是流量通道（后续用训练集统计量标准化），
    后面可以拼接日历特征。返回值同时给出特征名和目标通道数。
    """
    values = df.to_numpy(dtype=np.float32)
    n_det = values.shape[1]
    names = list(df.columns)

    if add_time_features:
        tf = build_time_features(df.index)
        values = np.concatenate([values, tf], axis=1)
        names = names + TIME_FEATURE_NAMES

    return values, names, n_det
