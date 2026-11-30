"""滑动窗口样本构造与按时间切分。

关键点：
1. 训练/验证/测试按时间顺序切分，验证集和测试集之间留出 horizon 个点的
   间隔，避免滑窗重叠造成的信息泄漏；
2. 标准化只用训练集统计量；
3. 同时保留未标准化的目标值，指标统一在原始流量单位（辆/5 分钟）上计算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config
from features import build_feature_frame


class Standardizer:
    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.std_ = np.where(std < 1e-6, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std_ + self.mean_


def make_windows(
    x: np.ndarray, n_targets: int, seq_len: int, horizon: int, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把序列切成 (样本, 历史窗口, 特征) 与 (样本, 预测步长, 目标)。

    返回的 origin 为每条样本第一个预测点在该片段中的位置。
    """
    n = len(x) - seq_len - horizon + 1
    if n <= 0:
        raise ValueError("序列太短，无法构造滑窗样本")
    idx = np.arange(0, n, stride)
    xs = np.stack([x[i:i + seq_len] for i in idx]).astype(np.float32)
    ys = np.stack([x[i + seq_len:i + seq_len + horizon, :n_targets] for i in idx]).astype(np.float32)
    return xs, ys, idx + seq_len


def build_dataset(
    df: pd.DataFrame,
    cfg: Config,
    add_time_features: bool = True,
    ratios: dict | None = None,
) -> dict:
    """构造 train/val/test 三个数据集以及配套的元信息。

    ratios 可选: {"train": float, "val": float}，覆盖 Config 默认值；
    test 比例 = 1 - train - val。
    """
    values, names, n_det = build_feature_frame(df, add_time_features=add_time_features)
    raw = df.to_numpy(dtype=np.float32)
    T = len(values)

    train_ratio = ratios["train"] if ratios else cfg.train_ratio
    val_ratio = ratios["val"] if ratios else cfg.val_ratio
    n_train = int(T * train_ratio)
    n_val = int(T * val_ratio)

    segments = {
        # 各片段的绝对起始位置；val/test 前各空出 horizon 个点
        "train": (0, n_train),
        "val": (n_train + cfg.horizon, n_train + cfg.horizon + n_val),
        "test": (n_train + cfg.horizon + n_val + cfg.horizon, T),
    }

    scaler = Standardizer().fit(values[:n_train, :n_det])

    splits = {}
    for split, (start, end) in segments.items():
        seg = values[start:end].copy()
        seg_raw = raw[start:end].copy()
        seg[:, :n_det] = scaler.transform(seg[:, :n_det])

        xs, ys, origin = make_windows(seg, n_det, cfg.seq_len, cfg.horizon, cfg.stride)
        _, ys_raw, _ = make_windows(seg_raw, n_det, cfg.seq_len, cfg.horizon, cfg.stride)

        origin_abs = origin + start
        target_times = np.stack([df.index[origin_abs + h].to_numpy() for h in range(cfg.horizon)], axis=1)

        splits[split] = {
            "x": xs,
            "y": ys,            # 标准化后的目标，用于训练
            "y_raw": ys_raw,    # 原始单位的目标，用于评估
            "origin": origin_abs,
            "target_times": target_times,
        }

    return {
        "splits": splits,
        "scaler": scaler,
        "n_det": n_det,
        "n_features": values.shape[1],
        "feature_names": names,
        "raw_series": raw,
        "n_timesteps": T,
    }


def augment_windows(x: np.ndarray, aug: dict, seed: int = 42) -> np.ndarray:
    """对训练集滑窗做数据增强（只应在训练集上调用）。

    aug 支持：
      noise  + noise_std   加性高斯噪声
      scale   ±10% 随机幅值缩放
      mask    + mask_ratio 随机置零
    """
    if not aug:
        return x
    rng = np.random.default_rng(seed)
    out = x.copy()
    if aug.get("noise"):
        out += rng.normal(0.0, float(aug.get("noise_std", 0.02)), out.shape).astype(np.float32)
    if aug.get("scale"):
        factors = rng.uniform(0.9, 1.1, size=(len(out), 1, 1)).astype(np.float32)
        out *= factors
    if aug.get("mask"):
        mask = rng.random(out.shape) < float(aug.get("mask_ratio", 0.02))
        out[mask] = 0.0
    if aug.get("channel_drop"):
        n_feat = out.shape[2]
        n_drop = max(1, int(n_feat * 0.05))
        drop_cols = rng.choice(n_feat, n_drop, replace=False)
        out[:, :, drop_cols] = 0.0
    return out.astype(np.float32)


def describe_dataset(data: dict, cfg: Config) -> dict:
    s = data["splits"]
    return {
        "n_timesteps": data["n_timesteps"],
        "n_features": data["n_features"],
        "n_detectors": data["n_det"],
        "seq_len": cfg.seq_len,
        "horizon": cfg.horizon,
        "samples": {k: int(len(v["x"])) for k, v in s.items()},
    }
