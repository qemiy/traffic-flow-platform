"""数据集页：真实 PeMS 数据可视化、检测器/时间筛选、刷新与自动刷新。"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import CONFIG
from dataset import build_dataset
from views import common as c


def render() -> None:
    st.title("数据集")
    st.caption("真实观测数据 · 每 5 分钟一个采样点 · 单位：辆/5 分钟")

    manifest = c.read_manifest()
    if not manifest:
        st.error(
            "未找到真实数据清单 `data/data_manifest.json`。\n\n"
            "请先运行 `python download_real_data.py PEMS04`，本平台不会生成合成数据。"
        )
        return

    # ---- 数据来源与真实性 ----
    top1, top2, top3 = st.columns([2, 1, 1])
    with top1:
        st.markdown(f"### {manifest['full_name']}")
        st.markdown(
            f"**来源**：{manifest['source_url']}  \n"
            f"**地区**：{manifest['region']}  \n"
            f"**权威机构**：{manifest['original_authority']}"
        )
    with top2:
        st.success("真实数据 ✓\nis_real_data = true\nsynthetic = false")
    with top3:
        st.info(f"SHA256\n`{manifest['raw_file_sha256'][:20]}...`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("检测器", f"{manifest['selected_detectors']} / {manifest['raw_detectors_total']}")
    m2.metric("时间步", f"{manifest['raw_timesteps']:,}")
    m3.metric("采样间隔", f"{manifest['sample_interval_min']} 分钟")
    m4.metric("缺失值", manifest["missing_values_total"])
    m5.metric("异常截断", manifest["outliers_clipped"])

    st.caption(
        f"时间范围：{manifest['time_start']} ~ {manifest['time_end']}　"
        f"　时间连续升序：{'是' if manifest['time_contiguous'] else '否'}"
    )

    df, manifest_live, _ = c.get_bundle()

    # ---- 工具栏：刷新 ----
    t1, t2, t3 = st.columns([1, 1, 3])
    with t1:
        if st.button("刷新数据", icon=":material/refresh:", width="stretch"):
            c.refresh_data()
            st.rerun()
    with t2:
        auto = st.toggle("自动刷新", value=False)
    with t3:
        interval = st.select_slider("自动刷新间隔", options=[2, 5, 10, 30], value=5,
                                    format_func=lambda s: f"{s} 秒", disabled=not auto)
    st.caption(f"数据文件：`{manifest_live['raw_file']}`　最后读取：{pd.Timestamp.now().strftime('%H:%M:%S')}")

    # ---- 筛选条件 ----
    f1, f2, f3 = st.columns([2, 2, 1])
    dets = list(df.columns)
    with f1:
        picked = st.multiselect("选择检测器（可多选）", dets, default=dets[:3])
    with f2:
        dmin, dmax = df.index.min().date(), df.index.max().date()
        rng = st.date_input("时间范围", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    with f3:
        freq_label = st.selectbox("聚合粒度", ["5 分钟（原始）", "15 分钟", "30 分钟", "1 小时"], index=0)

    freq_map = {"5 分钟（原始）": "5min", "15 分钟": "15min", "30 分钟": "30min", "1 小时": "1h"}

    def draw() -> None:
        if not picked:
            st.warning("请至少选择一个检测器。")
            return
        start, end = (rng if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax))
        sub = df.loc[str(start):str(end), picked]
        if sub.empty:
            st.warning("所选时间范围内没有数据。")
            return
        if freq_map[freq_label] != "5min":
            sub = sub.resample(freq_map[freq_label]).mean()

        st.markdown(f"#### 流量曲线（{len(picked)} 个检测器，{freq_label}）")
        st.line_chart(sub, height=420, x_label="时间", y_label="车流量（辆/5 分钟）")

        lows = sub.min().round(1).rename("最小")
        means = sub.mean().round(1).rename("均值")
        highs = sub.max().round(1).rename("最大")
        st.markdown("#### 区间统计（辆/5 分钟）")
        st.dataframe(pd.concat([lows, means, highs], axis=1).T, width="stretch")

        st.markdown("#### 数据明细")
        tab1, tab2 = st.tabs(["最近 100 行", "描述性统计"])
        with tab1:
            st.dataframe(sub.tail(100).sort_index(ascending=False), height=320, width="stretch")
        with tab2:
            st.dataframe(sub.describe().T.round(2), width="stretch")

    if auto:
        st.fragment(draw, run_every=f"{interval}s")()
    else:
        draw()

    with st.expander("查看数据清单 data_manifest.json"):
        st.code(json.dumps(manifest_live, ensure_ascii=False, indent=2), language="json")

    # ---- 数据集划分面板 ----
    st.divider()
    st.markdown("### 数据集划分")
    st.caption("按时间顺序切分，val / test 前各空出 horizon 个点以避免滑窗泄漏。")

    with st.form("split_form"):
        col_train, col_val, col_test = st.columns(3)
        with col_train:
            train_pct = st.slider("训练集比例", 50, 90, 70, 1, key="s_train")
        with col_val:
            val_pct = st.slider("验证集比例", 5, 40, 15, 1, key="s_val")
        with col_test:
            test_pct = 100 - train_pct - val_pct
            st.metric("测试集比例", f"{test_pct}%")

        det_col, _ = st.columns(2)
        with det_col:
            split_n_det = st.selectbox(
                "参与划分的检测器数",
                [8, 16, 32], index=2,
                help="选取前 N 个连续真实检测器参与后续训练 / 评估",
            )

        submitted = st.form_submit_button("执行划分", type="primary", icon=":material/scatter_plot:")

    if test_pct <= 0:
        st.error("训练 + 验证比例不能超过 100%。")
    elif submitted:
        df_sub = df.iloc[:, :split_n_det].copy()
        data = build_dataset(df_sub, CONFIG, ratios={
            "train": train_pct / 100.0, "val": val_pct / 100.0,
        })
        splits = data["splits"]

        # 计算每个切分的绝对时间边界
        T = len(df_sub)
        train_end = int(T * train_pct / 100.0)
        val_start = train_end + CONFIG.horizon
        val_end = val_start + int(T * val_pct / 100.0)
        test_start = val_end + CONFIG.horizon

        ranges = {
            "train": (0, train_end),
            "val": (val_start, val_end),
            "test": (test_start, T),
        }
        names_cn = {"train": "训练集", "val": "验证集", "test": "测试集"}
        colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

        # 指标卡
        k1, k2, k3 = st.columns(3)
        for col, key in zip((k1, k2, k3), ("train", "val", "test")):
            s = splits[key]
            t0 = df_sub.index[ranges[key][0]] if ranges[key][0] < len(df_sub) else df_sub.index[-1]
            t1 = df_sub.index[min(ranges[key][1] - 1, len(df_sub) - 1)]
            col.metric(
                names_cn[key],
                f"{len(s['x']):,} 样本",
                f"{t0:%m-%d %H:%M} ~ {t1:%m-%d %H:%M}",
            )

        # 可视化切分在时间轴上的位置
        st.markdown("#### 切分边界（时间轴）")
        band_dates = pd.to_datetime(df_sub.index)
        mask_train = (band_dates >= df_sub.index[0]) & (band_dates <= df_sub.index[train_end - 1])
        mask_val = (band_dates >= df_sub.index[val_start]) & (band_dates <= df_sub.index[val_end - 1])
        mask_test = (band_dates >= df_sub.index[test_start]) & (band_dates <= band_dates[-1])

        band = pd.DataFrame(index=band_dates)
        band["训练集"] = [1.0 if m else float("nan") for m in mask_train]
        band["验证集"] = [1.0 if m else float("nan") for m in mask_val]
        band["测试集"] = [1.0 if m else float("nan") for m in mask_test]
        st.area_chart(band, height=140, stack=False)

        # 切分说明
        st.markdown("#### 详细边界")
        for key in ("train", "val", "test"):
            a, b = ranges[key]
            st.markdown(
                f"- **{names_cn[key]}**：索引 `{a}` → `{b}`（共 {b - a} 个时间步）"
                f" · 滑窗样本数：**{len(splits[key]['x']):,}**"
                f" · 标准化统计量仅用训练集计算" if key == "train"
                else f"- **{names_cn[key]}**：索引 `{a}` → `{b}`（共 {b - a} 个时间步）"
                     f" · 滑窗样本数：**{len(splits[key]['x']):,}**"
                     f" · 起始处空出 {CONFIG.horizon} 个点避免泄漏"
            )

        st.success(
            f"划分完成：训练 {len(splits['train']['x']):,} / 验证 "
            f"{len(splits['val']['x']):,} / 测试 {len(splits['test']['x']):,}。"
            f" 训练页会在点「开始训练」时重新按当前比例切分。",
            icon=":material/check_circle:",
        )


render()
