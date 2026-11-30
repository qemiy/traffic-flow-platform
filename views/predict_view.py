"""预测页：选择模型 / 检测器 / 时刻，查看未来 30 分钟预测与真实值对比。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
from views import common as c

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei",
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans SC",
    "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

# 注册仓库内置中文字体（云端 Linux 无系统中文字体时使用）
from pathlib import Path as _Path

import matplotlib.font_manager as _fm

_repo_font = _Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansSC-Regular.otf"
if _repo_font.exists():
    try:
        _fm.fontManager.addfont(str(_repo_font))
    except Exception:
        pass

# 系统字体兜底：若云端已安装 Noto CJK / 文泉驿，也一并注册
for _fp in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
):
    if __import__("os").path.exists(_fp):
        try:
            _fm.fontManager.addfont(_fp)
        except Exception:
            pass


def render() -> None:
    st.title("预测")
    st.caption("基于真实 PeMS04 数据训练的真实权重 · 历史 60 分钟 → 预测未来 30 分钟")

    manifest = c.read_manifest()
    if not manifest:
        st.error("未找到真实数据，请先运行 `python download_real_data.py PEMS04`。")
        return

    have_ckpt = [m for m in c.MODEL_LABELS if c.ckpt_for(m).exists()]
    if not have_ckpt:
        st.error("未找到任何模型权重，请先到「训练」页完成训练。")
        return

    df, manifest_live, data = c.get_bundle()
    test = data["splits"]["test"]
    raw_series = data["raw_series"]
    seq_len, horizon = CONFIG.seq_len, CONFIG.horizon
    n_det = data["n_det"]

    with st.sidebar:
        st.header("预测设置")
        model_name = st.selectbox("模型", have_ckpt, format_func=lambda m: c.MODEL_LABELS[m])
        det_idx = st.selectbox("检测器", list(range(n_det)), format_func=lambda i: f"det_{i:03d}")

        start_times = pd.to_datetime(test["target_times"][:, 0])
        dates = sorted(start_times.normalize().unique())
        date = st.date_input("选择日期（测试集范围内）", value=dates[len(dates) // 2],
                             min_value=dates[0], max_value=dates[-1])
        mask = start_times.normalize() == pd.Timestamp(date)
        if not mask.any():
            st.warning("该日期无测试样本。")
            return
        labels = [t.strftime("%H:%M") for t in start_times[mask]]
        chosen_label = st.selectbox("起始时刻", labels, index=len(labels) // 2)
        slot_idx = int(np.where(mask)[0][labels.index(chosen_label)])

    pred = c.get_predictions(model_name, c.ckpt_for(model_name).stat().st_mtime,
                             c.file_version(), c.data_token())
    if pred is None:
        st.error("权重加载失败，请重新训练。")
        return

    with st.expander("数据来源与真实性", expanded=False):
        st.markdown(
            f"- **数据集**：{manifest_live['full_name']}（`is_real_data=true`, `synthetic=false`）\n"
            f"- **来源**：{manifest_live['source_url']}\n"
            f"- **时间范围**：{manifest_live['time_start']} ~ {manifest_live['time_end']}，"
            f"{manifest_live['sample_interval_min']} 分钟采样\n"
            f"- **检测器**：选取 {manifest_live['selected_detectors']} 个连续检测器"
            f"（共 {manifest_live['raw_detectors_total']} 个）\n"
            f"- **单位**：{manifest_live['unit']}"
        )

    origin = int(test["origin"][slot_idx])
    hist_vals = raw_series[origin - seq_len: origin, det_idx]
    hist_times = df.index[origin - seq_len: origin]
    fc_vals = pred[slot_idx, :, det_idx]
    truth_vals = test["y_raw"][slot_idx, :, det_idx]
    fc_times = pd.to_datetime(test["target_times"][slot_idx])

    bridge_x = [hist_times[-1], *fc_times]
    bridge_pred = [float(hist_vals[-1]), *fc_vals.tolist()]
    bridge_truth = [float(hist_vals[-1]), *truth_vals.tolist()]
    window_mae = float(np.mean(np.abs(fc_vals - truth_vals)))

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(hist_times, hist_vals, color="#1f77b4", linewidth=2, label="历史观测（60 分钟）")
    ax.plot(bridge_x, bridge_pred, color="#d62728", linestyle="--", marker="o",
            linewidth=2, markersize=4, label=f"{c.MODEL_LABELS[model_name]} 预测（未来 30 分钟）")
    ax.plot(bridge_x, bridge_truth, color="#2ca02c", linestyle=":", marker="x",
            linewidth=1.6, markersize=4, label="真实值")
    ax.axvline(hist_times[-1], color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("时间")
    ax.set_ylabel("车流量（辆/5 分钟）")
    ax.set_title(f"det_{det_idx:03d}　{hist_times[-1].strftime('%Y-%m-%d %H:%M')} 起预测未来 30 分钟")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    metrics = c.load_metrics()
    overall = metrics.get("results", {}).get(model_name, {})
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("当前窗口 MAE", f"{window_mae:.2f}")
    k2.metric("整体测试 MAE", f"{overall.get('MAE', float('nan')):.2f}")
    k3.metric("整体测试 RMSE", f"{overall.get('RMSE', float('nan')):.2f}")
    k4.metric("整体测试 MAPE", f"{overall.get('MAPE(%)', float('nan')):.2f}%")

    tbl = pd.DataFrame({
        "未来分钟": [(h + 1) * 5 for h in range(horizon)],
        "预测值": np.round(fc_vals, 2),
        "真实值": np.round(truth_vals, 2),
        "绝对误差": np.round(np.abs(fc_vals - truth_vals), 2),
    })
    st.dataframe(tbl, width="stretch", hide_index=True)


render()
