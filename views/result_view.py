"""结果页：加载真实数据训练得到的 metrics.json 与全部图表。"""
from __future__ import annotations

import datetime

import pandas as pd
import streamlit as st

from config import CONFIG
from views import common as c

FIG_TABS = [
    ("训练曲线", "loss_curves.png"),
    ("模型对比", "model_comparison.png"),
    ("步长误差", "error_by_horizon.png"),
    ("检测器误差", "per_detector_mae.png"),
    ("预测曲线", "predictions.png"),
]


def render() -> None:
    st.title("结果")
    st.caption("全部指标来自真实 PEMS04 数据训练，读取自 outputs/metrics.json")

    m = c.load_metrics()
    if not m:
        st.warning("尚未找到 outputs/metrics.json，请先在「训练」页完成一次训练。")
        return

    if not (m.get("is_real_data") and not m.get("synthetic")):
        st.error("metrics.json 未标记为真实数据结果，拒绝展示。")
        return

    manifest = m.get("data_manifest", {})
    st.success(
        f"真实数据结果 ✓　{manifest.get('full_name', c.DATASET)}　"
        f"{manifest.get('time_start')} ~ {manifest.get('time_end')}　"
        f"{manifest.get('selected_detectors')} 个检测器　单位：{manifest.get('unit')}",
        icon=":material/verified:",
    )

    results = m["results"]
    best = m["best_model"]
    st.markdown(f"### 最佳模型：{c.MODEL_LABELS.get(best, best)}")

    k1, k2, k3, k4 = st.columns(4)
    bm = results[best]
    k1.metric("测试 MAE", f"{bm['MAE']:.3f}")
    k2.metric("测试 RMSE", f"{bm['RMSE']:.3f}")
    k3.metric("测试 MAPE", f"{bm['MAPE(%)']:.2f}%")
    naive = results.get("naive", {}).get("MAE")
    if naive:
        k4.metric("较 Naive 基线", f"{(naive - bm['MAE']) / naive * 100:.1f}%")

    # ---- 指标总表 ----
    tbl = pd.DataFrame([{
        "模型": c.MODEL_LABELS.get(k, k),
        "MAE": round(v["MAE"], 3),
        "RMSE": round(v["RMSE"], 3),
        "MAPE(%)": round(v["MAPE(%)"], 2),
        "参数量": str(m.get("params", {}).get(k, "—")),
    } for k, v in results.items()])
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### 模型对比（辆/5 分钟）")
        st.dataframe(tbl, width="stretch", hide_index=True)
    with right:
        st.markdown("#### MAE 对比")
        chart_df = pd.DataFrame({"MAE": {c.MODEL_LABELS.get(k, k): v["MAE"] for k, v in results.items()}})
        st.bar_chart(chart_df, height=300, horizontal=True)

    # ---- 细节表 ----
    deep = [k for k in results if k not in ("naive", "seasonal_naive")]
    if deep:
        st.markdown("#### 分步长 MAE")
        hor = pd.DataFrame({
            c.MODEL_LABELS.get(k, k): m["details"][k]["MAE_by_horizon"] for k in deep
        })
        hor.index = [f"+{(i + 1) * 5} 分钟" for i in range(len(hor))]
        st.dataframe(hor.round(2).T, width="stretch")

        st.markdown("#### 高峰 / 平峰 MAE")
        per = pd.DataFrame([{
            "模型": c.MODEL_LABELS.get(k, k),
            "高峰 MAE": m["details"][k]["period"].get("peak_MAE"),
            "平峰 MAE": m["details"][k]["period"].get("offpeak_MAE"),
        } for k in deep])
        st.dataframe(per, width="stretch", hide_index=True)

    # ---- 图表 ----
    st.markdown("### 图表")
    tabs = st.tabs([name for name, _ in FIG_TABS])
    for tab, (_, fname) in zip(tabs, FIG_TABS):
        with tab:
            p = c.FIG_DIR / fname
            if p.exists():
                st.image(str(p), width="stretch")
            else:
                st.info(f"缺少图表 {fname}，请重新运行训练。")

    # ---- 模型导出 ----
    st.divider()
    st.markdown("### 模型导出")
    st.caption("把训练好的 PyTorch 权重导出为 ONNX，便于在其他框架或服务端部署")

    flash = st.session_state.pop("export_flash", None)
    if flash:
        st.success(flash, icon=":material/check_circle:")

    deep_models = [k for k in results if k not in ("naive", "seasonal_naive")]
    n_det_data = int(manifest.get("selected_detectors", 32))
    n_features = n_det_data + 5  # 流量通道 + 5 个日历特征

    exp_left, exp_right = st.columns([3, 2], vertical_alignment="bottom")
    with exp_left:
        export_choice = st.selectbox(
            "选择要保存的模型",
            deep_models,
            index=deep_models.index(best) if best in deep_models else 0,
            format_func=lambda k: c.MODEL_LABELS.get(k, k),
            key="export_model_choice",
        )
    with exp_right:
        if st.button("保存并导出 ONNX", type="primary", icon=":material/save:", width="stretch"):
            ckpt = c.ckpt_for(export_choice)
            if not ckpt.exists():
                st.error(f"缺少权重 {ckpt.name}，请先训练该模型。")
            else:
                try:
                    with st.spinner(f"正在导出 {c.MODEL_LABELS[export_choice]} ..."):
                        p = c.export_onnx(export_choice, n_features, n_det_data)
                    st.session_state["export_flash"] = (
                        f"已保存 {p.name}（{p.stat().st_size / 1e6:.2f} MB），"
                        f"输入 (B, {CONFIG.seq_len}, {n_features}) → 输出 (B, {CONFIG.horizon}, {n_det_data})"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"导出失败：{exc}")

    st.markdown("#### 已保存模型")
    files = c.list_exports()
    if not files:
        st.info("暂无保存的模型，点击上方按钮导出第一个 ONNX 模型。")
    else:
        for p in files:
            f1, f2, f3 = st.columns([3, 2, 1])
            f1.markdown(f"**{p.stem}**　`{p.name}`")
            mt = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            f2.caption(f"{p.stat().st_size / 1e6:.2f} MB · {mt}")
            f3.download_button(
                "下载",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/octet-stream",
                key=f"dl_{p.name}",
                width="stretch",
            )

    with st.expander("配置与数据溯源"):
        st.markdown(
            f"- **数据文件**：`{manifest.get('raw_file')}`\n"
            f"- **SHA256**：`{manifest.get('raw_file_sha256')}`\n"
            f"- **时间范围**：{manifest.get('time_start')} ~ {manifest.get('time_end')}"
            f"（{manifest.get('sample_interval_min')} 分钟采样）\n"
            f"- **训练/验证/测试切分**：{manifest.get('split_ranges')}\n"
            f"- **预测日期**：{m.get('prediction_day')}\n"
            f"- **随机种子**：{m.get('config', {}).get('seed')}"
        )


render()
