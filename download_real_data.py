"""下载并校验真实 PeMS 基准数据（PEMS04）。

数据源：XDZhelheim/STAEformer 仓库镜像（原始数据来自 Caltrans PeMS，
为 STSGCN/ASTGCN 等论文广泛使用的 PEMS04 基准，包含真实测量的
车流量 / 占有率 / 速度）。该脚本只做真实数据下载，绝不生成任何合成数据。

用法：
    python download_real_data.py
"""
from __future__ import annotations

import hashlib
import json
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np

from config import DATA_DIR

RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# 真实数据集注册表（仅列出真实测量基准，禁止在此添加合成项）
DATASETS = {
    "PEMS04": {
        "full_name": "PEMS04 (Caltrans PeMS District 4)",
        "region": "美国加州旧金山湾区 (San Francisco Bay Area)",
        "start": "2018-01-01 00:00:00",
        "sample_interval_min": 5,
        "n_detectors_total": 307,
        "features": ["flow", "occupancy", "speed"],
        "flow_unit": "辆/5分钟",
        "expected_timesteps": 16992,  # 59 天 × 288 点/天 (2018-01-01 ~ 2018-02-28)
        "url": "https://raw.githubusercontent.com/XDZhelheim/STAEformer/main/data/PEMS04/data.npz",
        "source_repo": "https://github.com/XDZhelheim/STAEformer",
        "original_authority": "https://pems.dot.ca.gov/",
    },
    "PEMS08": {
        "full_name": "PEMS08 (Caltrans PeMS District 8)",
        "region": "美国加州圣贝纳迪诺地区 (San Bernardino)",
        "start": "2016-07-01 00:00:00",
        "sample_interval_min": 5,
        "n_detectors_total": 170,
        "features": ["flow", "occupancy", "speed"],
        "flow_unit": "辆/5分钟",
        "expected_timesteps": 17856,  # 62 天 × 288
        "url": "https://raw.githubusercontent.com/XDZhelheim/STAEformer/main/data/PEMS08/data.npz",
        "source_repo": "https://github.com/XDZhelheim/STAEformer",
        "original_authority": "https://pems.dot.ca.gov/",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, timeout: int = 120) -> None:
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r  下载 {dest.name}: {got/1e6:.1f}/{total/1e6:.1f} MB", end="", flush=True)
    print()


def validate_npz(path: Path, meta: dict) -> dict:
    data = np.load(path)
    if "data" not in data.files:
        raise ValueError(f"{path} 中缺少 'data' 键，文件可能损坏或不是 PEMS 基准格式")
    arr = data["data"]
    if arr.ndim != 3:
        raise ValueError(f"期望 3 维数组 (T, N, C)，实际 {arr.shape}")
    t, n, c = arr.shape
    if t != meta["expected_timesteps"]:
        # 不强制相等，但记录警告（不同镜像版本可能略有差异）
        print(f"  [注意] 时间步数 {t} 与预期 {meta['expected_timesteps']} 不同，将以实际长度为准")
    flow = arr[:, :, 0]
    info = {
        "shape": [int(t), int(n), int(c)],
        "keys": list(data.files),
        "dtype": str(arr.dtype),
        "flow_min": float(np.nanmin(flow)),
        "flow_max": float(np.nanmax(flow)),
        "flow_mean": float(np.nanmean(flow)),
        "flow_nan": int(np.isnan(flow).sum()),
    }
    return info


def main(name: str = "PEMS04") -> None:
    if name not in DATASETS:
        raise ValueError(f"未知数据集 {name}，可选 {list(DATASETS)}")
    meta = DATASETS[name]
    dest = RAW_DIR / f"{name}_data.npz"

    if not dest.exists():
        print(f"[下载] {meta['full_name']}")
        print(f"  地址: {meta['url']}")
        try:
            download(meta["url"], dest)
        except Exception as e:
            print(f"[失败] 下载真实数据失败: {type(e).__name__}: {e}", file=sys.stderr)
            print("[停止] 未获得真实数据，不会生成任何合成数据。", file=sys.stderr)
            print("       请手动下载并放到:", dest, file=sys.stderr)
            sys.exit(2)
    else:
        print(f"[跳过] 已存在 {dest}")

    sha = sha256_file(dest)
    info = validate_npz(dest, meta)
    print(f"[校验] SHA256 = {sha}")
    print(f"[校验] shape = {info['shape']} (T时间步, N检测器, C特征)")
    print(f"[校验] flow 通道: min={info['flow_min']:.2f} max={info['flow_max']:.2f} "
          f"mean={info['flow_mean']:.2f} nan={info['flow_nan']} 单位={meta['flow_unit']}")

    # 落盘原始文件信息（供 manifest 使用）
    record = {
        "dataset": name,
        "full_name": meta["full_name"],
        "file": str(dest),
        "size_bytes": dest.stat().st_size,
        "sha256": sha,
        "url": meta["url"],
        "source_repo": meta["source_repo"],
        "original_authority": meta["original_authority"],
        "region": meta["region"],
        "start": meta["start"],
        "sample_interval_min": meta["sample_interval_min"],
        "n_detectors_total": meta["n_detectors_total"],
        "features": meta["features"],
        "flow_unit": meta["flow_unit"],
        "is_real_data": True,
        "synthetic": False,
        "npz": info,
    }
    with open(RAW_DIR / f"{name}_fileinfo.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"[完成] 原始文件信息已写入 {RAW_DIR / (name + '_fileinfo.json')}")


if __name__ == "__main__":
    dataset = sys.argv[1] if len(sys.argv) > 1 else "PEMS04"
    main(dataset)
