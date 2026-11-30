"""训练页：选择模型与超参，启动真实数据训练，并实时可视化训练过程。"""
from __future__ import annotations

import subprocess
import sys
import time

import pandas as pd
import streamlit as st

from config import CONFIG, SUPPORTED_MODELS
from views import common as c


def _start_training(models: list[str], epochs: int, lr: float, batch: int, n_det: int) -> None:
    c.TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    c.PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if c.PROGRESS_PATH.exists():
        c.PROGRESS_PATH.unlink()

    cmd = [
        sys.executable, "-u", "run_experiments.py",
        "--dataset", c.DATASET,
        "--n-detectors", str(n_det),
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch-size", str(batch),
        "--progress", str(c.PROGRESS_PATH),
        "--models", *models,
    ]
    fh = open(c.TRAIN_LOG, "w", encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        cmd, cwd=str(c.ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env,
    )
    st.session_state["train_proc"] = proc
    st.session_state["train_fh"] = fh
    st.session_state["train_started"] = time.strftime("%Y-%m-%d %H:%M:%S")


def _is_running() -> bool:
    proc = st.session_state.get("train_proc")
    if proc is None:
        return False
    return proc.poll() is None


def _close_log() -> None:
    """训练结束后释放日志句柄，避免长期占用 outputs/logs/run_real.log。"""
    fh = st.session_state.pop("train_fh", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass


def _summarize(events: list[dict], total_models: int, planned_epochs: int) -> dict:
    run = next((e for e in events if e.get("event") == "run_start"), {})
    started = [e["model"] for e in events if e.get("event") == "model_start"]
    ended = [e["model"] for e in events if e.get("event") == "model_end"]
    epochs_of: dict[str, int] = {}
    last_epoch: dict | None = None
    for e in events:
        if e.get("event") == "epoch":
            epochs_of[e["model"]] = max(epochs_of.get(e["model"], 0), int(e["epoch"]))
            last_epoch = e
    current = next((m for m in started if m not in ended), None)
    done = any(e.get("event") == "done" for e in events)
    frac = 0.0
    if total_models:
        frac = (len(ended) + (epochs_of.get(current, 0) / max(planned_epochs, 1) if current else 0)) / total_models
    return {
        "run": run, "started": started, "ended": ended, "current": current,
        "epochs_of": epochs_of, "last_epoch": last_epoch, "done": done,
        "frac": min(frac, 1.0),
    }


def _monitor(total_models: int, planned_epochs: int) -> None:
    events = c.read_progress()
    s = _summarize(events, total_models, planned_epochs)
    running = _is_running()
    if not running:
        _close_log()

    if not events and not running:
        st.info("尚未开始训练。填写上方配置后点击「开始训练」。")
        return

    if running:
        st.status(f"训练进行中 · 当前模型：{c.MODEL_LABELS.get(s['current'], s['current'] or '准备数据')}",
                  state="running", expanded=True)
    elif s["done"]:
        st.success(f"训练完成 · 最佳模型：{c.MODEL_LABELS.get(s['run'].get('best_model'), s['run'].get('best_label', ''))}")
    else:
        st.error("训练进程已结束，但未收到完成事件，请查看下方日志。")

    st.progress(s["frac"], text=f"整体进度 {s['frac'] * 100:.0f}%（{len(s['ended'])}/{total_models} 个模型）")

    le = s["last_epoch"] or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("当前模型", c.MODEL_LABELS.get(s["current"], "—") if s["current"] else "—")
    m2.metric("Epoch", f"{le.get('epoch', 0)} / {planned_epochs}")
    m3.metric("训练 MSE", f"{le.get('train_loss', float('nan')):.5f}" if le else "—")
    m4.metric("验证 MAE", f"{le.get('val_mae', float('nan')):.5f}" if le else "—")
    if le.get("early_stop"):
        st.warning(f"已触发早停（最佳验证 MAE {le.get('best_val_mae'):.5f}），切换到下一个模型。")

    # ---- 实时曲线 ----
    rounds = [e for e in events if e.get("event") == "epoch"]
    if rounds:
        df = pd.DataFrame([{"模型": c.MODEL_LABELS.get(e["model"], e["model"]),
                            "epoch": e["epoch"], "验证 MAE": e["val_mae"],
                            "训练 MSE": e["train_loss"]} for e in rounds])
        left, right = st.columns(2)
        with left:
            st.markdown("**验证集 MAE（越小越好）**")
            st.line_chart(df.pivot_table(index="epoch", columns="模型", values="验证 MAE"), height=260)
        with right:
            st.markdown("**训练 MSE**")
            st.line_chart(df.pivot_table(index="epoch", columns="模型", values="训练 MSE"), height=260)

    # ---- 各模型结果 ----
    ends = [e for e in events if e.get("event") == "model_end"]
    if ends:
        st.markdown("**已完成模型（测试集，辆/5 分钟）**")
        tbl = pd.DataFrame([{
            "模型": c.MODEL_LABELS.get(e["model"], e["model"]),
            "MAE": e["metrics"]["MAE"],
            "RMSE": e["metrics"]["RMSE"],
            "MAPE(%)": e["metrics"]["MAPE(%)"],
            "实际轮数": e.get("epochs_run"),
            "最佳验证 MAE": round(e.get("best_val_mae") or float("nan"), 4),
        } for e in ends])
        st.dataframe(tbl, width="stretch", hide_index=True)

    # ---- 完成后加载图 ----
    if s["done"]:
        st.markdown("### 训练结果图")
        figs = st.session_state.get("done_figs")
        if figs is None:
            figs = [p for p in (c.FIG_DIR / "loss_curves.png", c.FIG_DIR / "predictions.png") if p.exists()]
            st.session_state["done_figs"] = figs
        if figs:
            g1, g2 = st.columns(2)
            for col, p in zip((g1, g2), figs[:2]):
                with col:
                    st.image(str(p), caption=p.name, width="stretch")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("查看完整结果页", icon=":material/insights:", width="stretch"):
                st.switch_page("views/result_view.py")
        with col_b:
            if st.button("去预测页体验", icon=":material/online_prediction:", width="stretch"):
                st.switch_page("views/predict_view.py")

    with st.expander("完整训练日志（outputs/logs/run_real.log）"):
        st.code(c.log_tail(60) or "（日志为空）", language="text")


def render() -> None:
    st.title("训练")
    st.caption("真实 PeMS04 数据 · 训练全程实时可视化 · 输出同时写入 outputs/logs/run_real.log")

    manifest = c.read_manifest()
    if not manifest:
        st.error("未找到真实数据，请先在项目目录运行 `python download_real_data.py PEMS04`。")
        return

    st.info(
        f"真实数据：{manifest['full_name']}　"
        f"{manifest['time_start']} ~ {manifest['time_end']}　"
        f"单位：{manifest['unit']}　`is_real_data=true`",
        icon=":material/verified:",
    )

    with st.form("train_form"):
        st.markdown("#### 训练配置")
        col1, col2, col3 = st.columns(3)
        with col1:
            models = st.multiselect(
                "选择模型", list(SUPPORTED_MODELS), default=list(SUPPORTED_MODELS),
                format_func=lambda m: c.MODEL_LABELS[m],
            )
        with col2:
            epochs = st.slider("训练轮数（epoch）", 1, 60, 30,
                              help="每个模型最多训练多少轮；触发早停会提前结束")
            lr = st.select_slider("学习率", options=[2e-4, 5e-4, 1e-3, 2e-3], value=1e-3)
        with col3:
            batch = st.selectbox("Batch size", [32, 64, 128], index=1)
            n_det = st.selectbox("参与训练检测器数", [16, 32], index=1)

        submitted = st.form_submit_button("开始训练", type="primary", icon=":material/play_arrow:")

    if submitted:
        if not models:
            st.warning("请至少选择一个模型。")
        elif _is_running():
            st.warning("已有训练任务在运行，请先停止或等待完成。")
        else:
            st.session_state.pop("done_figs", None)
            st.session_state["planned_models"] = models
            st.session_state["planned_epochs"] = epochs
            _start_training(models, epochs, float(lr), batch, n_det)
            st.rerun()

    planned_models = st.session_state.get("planned_models") or list(SUPPORTED_MODELS)
    planned_epochs = st.session_state.get("planned_epochs") or CONFIG.epochs

    status_col, stop_col = st.columns([3, 1])
    with status_col:
        if _is_running():
            st.caption(f"启动于 {st.session_state.get('train_started', '—')}")
        elif st.session_state.get("train_proc") is not None:
            st.caption("训练进程已结束。")
    with stop_col:
        if _is_running() and st.button("停止训练", icon=":material/stop_circle:", width="stretch"):
            st.session_state["train_proc"].terminate()
            _close_log()
            st.warning("已发送停止信号。")

    st.divider()
    st.fragment(_monitor, run_every="2s")(len(planned_models), planned_epochs)


render()
