"""数据生成、加载与清洗。

支持两种数据源：
  - pems：PeMS 风格，30 秒原始 -> 5 分钟重采样，多检测器车流量
  - nab ：NAB 风格时序，5 分钟粒度，含日周期与异常点（可直接放真实 NAB CSV）

流程：原始数据 -> 5 分钟重采样 -> 缺失值插值 -> 异常值截断。
如果没有真实数据文件，会自动生成一份合成数据，保证整个工程开箱即跑。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_DIR, SUPPORTED_SOURCES


# ---------------------------------------------------------------------------
# 合成数据：模拟 PeMS 检测器 30 秒粒度的车流量
# ---------------------------------------------------------------------------
def generate_synthetic(
    path=None,
    n_detectors: int = 8,
    days: int = 30,
    freq_sec: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """生成 PeMS 风格的合成交通流数据并落地为 CSV。"""
    path = DATA_DIR / "pems_raw_30s.csv" if path is None else path
    rng = np.random.default_rng(seed)

    steps_per_day = 24 * 3600 // 300           # 5 分钟粒度：每天 288 个点
    n5 = days * steps_per_day                  # 5 分钟粒度总长度
    t = np.arange(n5)
    hour = (t % steps_per_day) * 5.0 / 60.0
    dow = (t // steps_per_day) % 7
    weekend = (dow >= 5).astype(float)

    # 日周期：早高峰 8 点、晚高峰 18 点，凌晨低谷
    daily = 1.0 + 0.55 * np.exp(-((hour - 8) ** 2) / (2 * 1.2 ** 2)) \
                + 0.70 * np.exp(-((hour - 18) ** 2) / (2 * 1.5 ** 2)) \
                - 0.40 * np.exp(-((hour - 3) ** 2) / (2 * 2.0 ** 2))
    weekly = np.where(weekend > 0, 0.72, 1.0)
    trend = 1.0 + 0.12 * np.sin(2 * np.pi * t / (steps_per_day * 30))

    frames = {}
    for d in range(n_detectors):
        base = rng.uniform(320, 900)            # 每个检测器的基准流量（辆/5 分钟）
        level = base * daily * weekly * trend

        # AR(1) 噪声，模拟流量连续性
        noise = np.zeros(n5)
        eps = rng.normal(0, 0.06, n5)
        for i in range(1, n5):
            noise[i] = 0.85 * noise[i - 1] + eps[i]
        level = level * (1.0 + noise)

        # 突发事件：1% 的 5 分钟点出现 1.5~2.5 倍流量尖峰，并持续衰减
        n_inc = max(1, int(0.01 * n5))
        for start in rng.integers(0, n5 - 12, n_inc):
            length = rng.integers(2, 9)
            amp = rng.uniform(0.5, 1.5)
            level[start:start + length] *= 1.0 + amp * np.linspace(1, 0.2, length)

        # 传感器掉线：2% 的片段缺失（短缺口训练插值能力）
        for _ in range(rng.integers(8, 14)):
            start = rng.integers(0, n5 - 60)
            length = rng.integers(6, 60)
            level[start:start + length] = np.nan

        frames[f"det_{d + 1}"] = np.clip(level, 0, None)

    level5 = pd.DataFrame(frames, index=pd.date_range("2024-01-01", periods=n5, freq="5min"))

    # 把 5 分钟均值展开成 30 秒原始数据（10 个子样本），用于验证重采样流程
    sub = 300 // freq_sec
    rows = []
    stamps = []
    for i, ts in enumerate(level5.index):
        vals = level5.iloc[i].to_numpy(dtype=float)
        for k in range(sub):
            jitter = rng.normal(0, 0.10, size=vals.shape)
            rows.append(np.clip(vals / sub * (1 + jitter), 0, None))
            stamps.append(ts + pd.Timedelta(seconds=k * freq_sec))
    raw = pd.DataFrame(rows, columns=level5.columns, index=pd.DatetimeIndex(stamps))
    raw.index.name = "timestamp"
    raw = raw.round(2)
    raw.to_csv(path, encoding="utf-8-sig")
    return raw


# ---------------------------------------------------------------------------
# 合成数据：模拟 NAB 风格时序（多变量 + 注入异常）
# ---------------------------------------------------------------------------
def generate_nab_synthetic(
    path=None,
    n_streams: int = 6,
    days: int = 30,
    seed: int = 7,
) -> pd.DataFrame:
    """生成 NAB 风格的 5 分钟粒度时序数据并落地为 CSV。

    真实 NAB 数据多为 ``timestamp,value``（可选 ``anomaly``）单列文件；
    这里把多条流拼成一张宽表，列名 ``value_1..value_N``，便于复用同一预测管线。
    若想用真实 NAB 数据，把同名 CSV（含 timestamp 列）放到 ``data/`` 即可。
    """
    path = DATA_DIR / "nab_raw_5min.csv" if path is None else path
    rng = np.random.default_rng(seed)

    spd = 24 * 3600 // 300   # 每天 288 个 5 分钟点
    n5 = days * spd
    t = np.arange(n5)
    hour = (t % spd) * 5.0 / 60.0

    frames = {}
    for s in range(n_streams):
        base = rng.uniform(25, 80)
        amp = rng.uniform(0.25, 0.55)
        phase = rng.uniform(0, 2 * np.pi)
        daily = 1.0 + amp * np.sin(2 * np.pi * hour / 24.0 + phase)
        trend = 1.0 + 0.08 * np.sin(2 * np.pi * t / (spd * 14) + phase)
        level = base * daily * trend

        # 有色噪声
        eps = rng.normal(0, 0.04, n5)
        noise = np.zeros(n5)
        for i in range(1, n5):
            noise[i] = 0.7 * noise[i - 1] + eps[i]
        level = level * (1.0 + noise)

        # 注入异常：尖峰（3~6 sigma）与短时水平漂移
        n_spike = max(1, int(0.006 * n5))
        for idx in rng.integers(0, n5, n_spike):
            level[idx] *= rng.uniform(3.0, 6.0)
        n_shift = rng.integers(2, 5)
        for _ in range(n_shift):
            start = rng.integers(0, n5 - 40)
            length = rng.integers(6, 36)
            level[start:start + length] *= rng.uniform(1.6, 2.4)

        # 少量缺失
        for _ in range(rng.integers(3, 7)):
            start = rng.integers(0, n5 - 30)
            level[start:start + rng.integers(3, 20)] = np.nan

        frames[f"value_{s + 1}"] = np.clip(level, 0, None)

    df = pd.DataFrame(frames, index=pd.date_range("2024-03-01", periods=n5, freq="5min"))
    df.index.name = "timestamp"
    df = df.round(3)
    df.to_csv(path, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------------------
# 读取与清洗
# ---------------------------------------------------------------------------
def _default_path(source: str):
    return DATA_DIR / ("pems_raw_30s.csv" if source == "pems" else "nab_raw_5min.csv")


def load_raw(path=None, source: str = "pems") -> pd.DataFrame:
    """读取原始宽表（timestamp + 各列），缺失则按数据源生成。"""
    if source not in SUPPORTED_SOURCES:
        raise ValueError(f"未知数据源 {source}，可选 {SUPPORTED_SOURCES}")
    path = _default_path(source) if path is None else path
    if not path.exists():
        if source == "pems":
            generate_synthetic(path)
        else:
            generate_nab_synthetic(path)
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    df = df.sort_index()
    return df


def resample_5min(df: pd.DataFrame) -> pd.DataFrame:
    """30 秒 -> 5 分钟重采样（取均值），统一预测粒度。"""
    return df.resample("5min").mean()


def clean_frame(df: pd.DataFrame, max_gap: int = 6, clip: bool = True) -> pd.DataFrame:
    """缺失值处理 + 可选异常值截断。

    - 短缺口（<= max_gap 个 5 分钟点，即 30 分钟）线性插值；
    - 剩余缺口前向/后向填充；
    - clip=True 时用中位数 ± 6 倍 IQR 截断尖峰，抑制传感器故障导致的异常读数。
    """
    df = df.interpolate(method="time", limit=max_gap, limit_direction="both")
    df = df.ffill().bfill()

    if clip:
        q1 = df.quantile(0.25)
        q3 = df.quantile(0.75)
        iqr = q3 - q1
        lower = (q1 - 6 * iqr).clip(lower=0)
        upper = q3 + 6 * iqr
        df = df.clip(lower=lower, upper=upper, axis=1)
    return df


def prepare_dataframe(path=None, source: str = "pems", clip: bool = True) -> tuple[pd.DataFrame, dict]:
    """完整的数据准备入口，返回 5 分钟粒度干净数据和数据统计信息。"""
    if source not in SUPPORTED_SOURCES:
        raise ValueError(f"未知数据源 {source}，可选 {SUPPORTED_SOURCES}")
    raw = load_raw(path, source=source)
    df = resample_5min(raw)
    missing_before = float(df.isna().mean().mean())
    df = clean_frame(df, clip=clip)
    info = {
        "source": source,
        "raw_shape": list(raw.shape),
        "resampled_shape": list(df.shape),
        "missing_ratio_before_clean": round(missing_before, 4),
        "missing_ratio_after_clean": round(float(df.isna().mean().mean()), 6),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "n_series": int(df.shape[1]),
        "columns": list(df.columns),
    }
    out_name = "pems_5min_clean.csv" if source == "pems" else "nab_5min_clean.csv"
    df.to_csv(DATA_DIR / out_name, encoding="utf-8-sig")
    return df, info
