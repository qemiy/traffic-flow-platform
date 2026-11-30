"""真实交通数据加载、数据清单（manifest）与真实性硬门槛。

只使用真实测量的 PeMS 基准数据（PEMS04 / PEMS08），绝不调用任何合成生成函数。
若真实文件缺失或格式校验失败，本模块会直接抛出异常并终止，而不是回退到合成数据。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config, DATA_DIR

RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"


class RealDataError(RuntimeError):
    """真实数据缺失或校验失败时抛出，禁止静默回退到合成数据。"""


# ---------------------------------------------------------------------------
# 真实性硬门槛
# ---------------------------------------------------------------------------
def assert_real_data_available(name: str = "PEMS04") -> Path:
    """检查真实数据文件是否存在且通过基本校验；失败则报错停止。"""
    path = RAW_DIR / f"{name}_data.npz"
    if not path.exists():
        raise RealDataError(
            f"未找到真实数据文件: {path}\n"
            f"请先运行 `python download_real_data.py {name}` 下载真实 PeMS 数据，\n"
            f"或手动将 {name} 的真实 npz 放到该路径。\n"
            f"本工程禁止使用合成数据，不会自动生成。"
        )
    fileinfo = RAW_DIR / f"{name}_fileinfo.json"
    if not fileinfo.exists():
        raise RealDataError(
            f"缺少原始文件校验信息 {fileinfo}，请先运行 download_real_data.py。"
        )
    meta = json.loads(fileinfo.read_text(encoding="utf-8"))
    if not meta.get("is_real_data") or meta.get("synthetic"):
        raise RealDataError(f"{fileinfo} 未标记为真实数据，拒绝使用。")
    return path


# ---------------------------------------------------------------------------
# 加载真实 npz -> 宽表
# ---------------------------------------------------------------------------
def _load_raw_npz(name: str) -> tuple[np.ndarray, dict]:
    path = assert_real_data_available(name)
    data = np.load(path)
    if "data" not in data.files:
        raise RealDataError(f"{path} 缺少 'data' 键")
    arr = data["data"]
    if arr.ndim != 3:
        raise RealDataError(f"{path} 期望 (T,N,C)，实际 {arr.shape}")
    meta = json.loads((RAW_DIR / f"{name}_fileinfo.json").read_text(encoding="utf-8"))
    return arr.astype(np.float32), meta


def _build_timestamps(meta: dict, t: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(meta["start"])
    freq = f"{meta['sample_interval_min']}min"
    idx = pd.date_range(start=start, periods=t, freq=freq)
    return idx


def select_contiguous_detectors(n_total: int, n_select: int, offset: int = 0) -> list[int]:
    """选取一段连续的检测器索引（真实数据子集，不是生成）。"""
    if n_select > n_total:
        raise RealDataError(f"请求 {n_select} 个检测器，但数据只有 {n_total} 个")
    if offset + n_select > n_total:
        offset = max(0, n_total - n_select)
    return list(range(offset, offset + n_select))


def npz_to_flow_dataframe(name: str = "PEMS04", n_detectors: int = 32, detector_offset: int = 0):
    """把真实 npz 的 flow 通道转成宽表 DataFrame（timestamp + 检测器列）。

    返回 (df, meta, selected_indices)。时间升序、5 分钟等间隔、连续无断档。
    """
    arr, meta = _load_raw_npz(name)
    t, n_total, c = arr.shape
    indices = select_contiguous_detectors(n_total, n_detectors, detector_offset)
    flow = arr[:, indices, 0]  # 通道 0 = flow（车流量）
    idx = _build_timestamps(meta, t)

    # 强校验：时间必须连续升序、等间隔
    if not idx.is_monotonic_increasing:
        raise RealDataError("时间戳非升序")
    diffs = np.diff(idx.view("int64"))
    if not (diffs == diffs[0]).all():
        raise RealDataError("时间戳不等间隔（存在断档）")

    cols = [f"det_{i:03d}" for i in indices]
    df = pd.DataFrame(flow, index=idx, columns=cols, dtype=np.float32)
    df.index.name = "timestamp"
    return df, meta, indices


# ---------------------------------------------------------------------------
# 清洗 + 数据清单
# ---------------------------------------------------------------------------
def _split_boundaries(t: int, cfg: Config) -> dict:
    """与 dataset.build_dataset 保持一致的切分边界，仅用于报告时间范围。"""
    n_train = int(t * cfg.train_ratio)
    n_val = int(t * cfg.val_ratio)
    h = cfg.horizon
    return {
        "train": (0, n_train),
        "val": (n_train + h, n_train + h + n_val),
        "test": (n_train + h + n_val + h, t),
    }


def clean_real_frame(df: pd.DataFrame, clip: bool = True) -> tuple[pd.DataFrame, dict]:
    """真实数据清洗：缺失插值 + 可选异常截断，返回清洗统计（不编造任何数值）。"""
    missing_before = int(df.isna().sum().sum())
    total = df.size
    df = df.interpolate(method="time", limit=6, limit_direction="both")
    df = df.ffill().bfill()
    missing_after = int(df.isna().sum().sum())

    clip_count = 0
    if clip:
        q1 = df.quantile(0.25)
        q3 = df.quantile(0.75)
        iqr = q3 - q1
        lower = (q1 - 6 * iqr).clip(lower=0)
        upper = q3 + 6 * iqr
        outlier_mask = (df < lower) | (df > upper)
        clip_count = int(outlier_mask.sum().sum())
        df = df.clip(lower=lower, upper=upper, axis=1)

    stats = {
        "missing_before": missing_before,
        "missing_after": missing_after,
        "missing_ratio": round(missing_before / total, 6) if total else 0.0,
        "outliers_clipped": clip_count,
        "clip_rule": "中位数 ± 6 倍 IQR（下限不低于 0）",
    }
    return df, stats


def write_data_manifest(
    name: str,
    meta: dict,
    df: pd.DataFrame,
    selected_indices: list[int],
    clean_stats: dict,
    cfg: Config,
) -> dict:
    """生成 data/data_manifest.json，包含全部溯源与核验字段。"""
    t = len(df)
    bounds = _split_boundaries(t, cfg)
    ranges = {}
    for split, (s, e) in bounds.items():
        seg = df.iloc[s:e]
        ranges[split] = {
            "start": str(seg.index.min()) if len(seg) else None,
            "end": str(seg.index.max()) if len(seg) else None,
            "n_timesteps": int(len(seg)),
        }

    raw_file = RAW_DIR / f"{name}_data.npz"
    manifest = {
        # 溯源
        "dataset": name,
        "full_name": meta["full_name"],
        "is_real_data": True,
        "synthetic": False,
        "source_url": meta["url"],
        "source_repo": meta["source_repo"],
        "original_authority": meta["original_authority"],
        "region": meta["region"],
        "data_description": (
            f"{meta['full_name']}，采集自 Caltrans PeMS 真实检测器观测值；"
            "本实验仅使用 flow（车流量）通道，选取一段连续检测器。"
        ),
        # 文件
        "raw_file": str(raw_file),
        "raw_file_size_bytes": raw_file.stat().st_size,
        "raw_file_sha256": meta["sha256"],
        "clean_file": str(DATA_DIR / f"{name}_clean.csv"),
        # 规模
        "raw_timesteps": int(meta["npz"]["shape"][0]),
        "raw_detectors_total": int(meta["n_detectors_total"]),
        "raw_features": meta["features"],
        "selected_detectors": len(selected_indices),
        "selected_detector_indices": selected_indices,
        "detector_selection": "连续切片（真实数据子集）",
        "unit": meta["flow_unit"],
        # 时间
        "sample_interval_min": meta["sample_interval_min"],
        "time_start": str(df.index.min()),
        "time_end": str(df.index.max()),
        "time_monotonic_increasing": bool(df.index.is_monotonic_increasing),
        "time_contiguous": bool(np.diff(df.index.view("int64")).std() == 0),
        # 清洗
        "missing_ratio_before_clean": clean_stats["missing_ratio"],
        "missing_values_total": clean_stats["missing_before"],
        "missing_values_after_clean": clean_stats["missing_after"],
        "outliers_clipped": clean_stats["outliers_clipped"],
        "clip_rule": clean_stats["clip_rule"],
        # 切分
        "train_ratio": cfg.train_ratio,
        "val_ratio": cfg.val_ratio,
        "seq_len": cfg.seq_len,
        "horizon": cfg.horizon,
        "split_ranges": ranges,
        # 生成信息
        "generated_by": "data_real.write_data_manifest",
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def prepare_real_dataframe(
    name: str = "PEMS04",
    n_detectors: int = 32,
    detector_offset: int = 0,
    clip: bool = True,
    cfg: Config | None = None,
) -> tuple[pd.DataFrame, dict]:
    """真实数据准备主入口：门槛校验 -> 加载 -> 清洗 -> 写 manifest -> 返回宽表。"""
    from config import CONFIG

    cfg = cfg or CONFIG
    # 1. 真实性硬门槛
    assert_real_data_available(name)
    # 2. 加载真实流量宽表
    df, meta, indices = npz_to_flow_dataframe(name, n_detectors, detector_offset)
    print(f"[真实数据] {meta['full_name']}")
    print(f"  文件: {RAW_DIR / (name + '_data.npz')} (SHA256={meta['sha256'][:16]}...)")
    print(f"  时间: {df.index.min()} ~ {df.index.max()}  间隔: {meta['sample_interval_min']}min  "
          f"检测器: {len(indices)}/{meta['n_detectors_total']}  单位: {meta['flow_unit']}")
    # 3. 清洗
    df, clean_stats = clean_real_frame(df, clip=clip)
    print(f"  清洗: 缺失 {clean_stats['missing_before']} -> {clean_stats['missing_after']}，"
          f"截断异常 {clean_stats['outliers_clipped']} 个")
    # 4. 落盘干净数据 + manifest
    df.to_csv(DATA_DIR / f"{name}_clean.csv", encoding="utf-8-sig")
    manifest = write_data_manifest(name, meta, df, indices, clean_stats, cfg)
    print(f"  manifest 已写入: {MANIFEST_PATH}")
    return df, manifest


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "PEMS04"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    df, manifest = prepare_real_dataframe(name, n)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
