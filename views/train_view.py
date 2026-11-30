"""训练页：侧边栏选模型、主区域看架构卡片，启动真实数据训练并实时可视化。"""
from __future__ import annotations

import inspect
import subprocess
import sys
import time

import pandas as pd
import streamlit as st

from config import CONFIG, SUPPORTED_MODELS
from views import common as c


# 优化器与调度器的显示名 → 内部标识
OPTIMIZERS = {
    "AdamW（推荐）": "adamw",
    "Adam": "adam",
    "SGD（动量 0.9）": "sgd",
}
SCHEDULERS = {
    "ReduceLROnPlateau（验证 MAE）": "plateau",
    "StepLR（阶梯衰减）": "steplr",
    "None（固定学习率）": "none",
}


# ---------------------------------------------------------------------------
# 模型架构元信息：卡片简介 + 层级结构文本
# ---------------------------------------------------------------------------
ARCH_META = {
    "lstm": {
        "subtitle": "长短期记忆网络 · 循环结构",
        "desc": (
            "两层 LSTM 逐时刻读取历史 60 分钟的多检测器流量，门控结构记住持续性拥堵；"
            "取最后时刻隐状态一次性输出未来 30 分钟。"
        ),
        "structure": """Input  (B, 12, n_features)
  └─ LSTM(input→64, num_layers=2, dropout=0.1)
       └─ 取最后时刻 h_T  (B, 64)
            └─ Dropout(0.1)
                 └─ Linear(64 → horizon × n_det)
                      └─ Reshape  →  (B, 6, n_det)""",
    },
    "gru": {
        "subtitle": "门控循环单元 · 循环结构",
        "desc": (
            "与 LSTM 同为循环结构，但只用重置门与更新门两个门，参数量更小、训练更快，"
            "在多检测器同步波动上表现稳定。"
        ),
        "structure": """Input  (B, 12, n_features)
  └─ GRU(input→64, num_layers=2, dropout=0.1)
       └─ 取最后时刻 h_T  (B, 64)
            └─ Dropout(0.1)
                 └─ Linear(64 → horizon × n_det)
                      └─ Reshape  →  (B, 6, n_det)""",
    },
    "transformer": {
        "subtitle": "自注意力编码器 · 并行结构",
        "desc": (
            "自注意力直接建模 12 个历史时刻两两之间的关系，无循环依赖、可并行计算，"
            "配合可学习位置编码捕捉时序先后。"
        ),
        "structure": """Input  (B, 12, n_features)
  └─ Linear(n_features → 64) + 可学习位置编码
       └─ TransformerEncoderLayer × 2
            · MultiheadAttention(nhead=4, norm_first=True)
            · FFN(64 → 128 → 64, GELU)
       └─ 取最后时刻  (B, 64)
            └─ Linear(64 → horizon × n_det)  →  (B, 6, n_det)""",
    },
    "tcn": {
        "subtitle": "时序卷积网络 · 因果卷积",
        "desc": (
            "堆叠膨胀因果卷积，感受野随层数指数扩张（膨胀率 1→2→4→8），"
            "严格只使用历史信息，适合长程依赖且训练稳定。"
        ),
        "structure": """Input  (B, 12, n_features) → 转置 (B, n_features, 12)
  └─ TemporalBlock × 4  (channels=64, kernel=3, dilation=1,2,4,8)
       · 两层 weight-norm 因果 Conv1d + ReLU + Dropout
       · 残差连接（1×1 卷积对齐通道）
  └─ 取最后时刻  (B, 64)
       └─ Linear(64 → horizon × n_det)  →  (B, 6, n_det)""",
    },
    "informer": {
        "subtitle": "稀疏注意力 · 长序列结构",
        "desc": (
            "改进版 Transformer：ProbSparse 稀疏注意力只对最关键的 query 计算完整注意力，"
            "配合编码器蒸馏与生成式解码，在长序列下显著省算力。"
        ),
        "structure": """Input  (B, 12, n_features)
  └─ Linear(n_features → 64) + 可学习位置编码
       └─ ProbSparse 编码器层 × 2
            · 仅对 top-u 个 query 算完整注意力，其余用 V 均值
            · 蒸馏层 Conv1d(k=3, stride=2) 逐层减半长度
  └─ 生成式解码器：horizon 个可学习 query token
       · ProbSparse 自注意力 + 对编码器记忆的交叉注意力 × 2
  └─ Linear(64 → n_det)  →  (B, 6, n_det)""",
    },
}


CLASS_NAMES = {
    "lstm": "RNNForecaster(cell='lstm')",
    "gru": "RNNForecaster(cell='gru')",
    "transformer": "TransformerForecaster",
    "tcn": "TCNForecaster",
    "informer": "InformerForecaster",
}


@st.cache_data(show_spinner=False)
def _param_count(model_name: str, n_features: int, n_targets: int) -> int:
    """按当前特征数构造模型并统计可训练参数量。"""
    from models import build_model, count_parameters

    return count_parameters(build_model(model_name, n_features, n_targets, CONFIG))


@st.cache_data(show_spinner=False)
def _model_source(model_name: str) -> str:
    """取出 models.py 中对应模型的类定义源码。"""
    from models import (
        InformerForecaster,
        RNNForecaster,
        TCNForecaster,
        TransformerForecaster,
    )

    cls = {
        "lstm": RNNForecaster,
        "gru": RNNForecaster,
        "transformer": TransformerForecaster,
        "tcn": TCNForecaster,
        "informer": InformerForecaster,
    }[model_name]
    return inspect.getsource(cls)


def _render_sidebar() -> list[str]:
    """侧边栏：勾选参与训练的模型。返回训练模型列表。"""
    with st.sidebar:
        st.markdown("### 模型")
        st.caption("勾选要参与训练的模型")
        chosen: list[str] = []
        for m in SUPPORTED_MODELS:
            if st.checkbox(c.MODEL_LABELS[m], value=True, key=f"sel_{m}"):
                chosen.append(m)
    return chosen


def _render_arch_summary(model_name: str, n_features: int, n_targets: int) -> None:
    """模型结构摘要卡片：参数量、输入输出、层级结构、源码。"""
    meta = ARCH_META[model_name]
    label = c.MODEL_LABELS[model_name]
    with st.container(border=True):
        st.markdown(f"### 模型结构摘要 · {label}")
        k1, k2, k3 = st.columns(3)
        k1.metric("可训练参数", f"{_param_count(model_name, n_features, n_targets):,}")
        k2.metric("输入形状", f"(B, {CONFIG.seq_len}, {n_features})")
        k3.metric("输出形状", f"(B, {CONFIG.horizon}, {n_targets})")

        st.markdown("**层级结构**")
        st.code(meta["structure"], language="text")

        st.markdown("**模型定义源码（models.py）**")
        st.code(_model_source(model_name), language="python")
        st.caption(f"实现类：`{CLASS_NAMES[model_name]}`")


def _render_arch_cards(n_features: int, n_targets: int) -> None:
    """「选择模型架构」区：每个模型一张卡片，点击后在下方生成结构摘要。"""
    st.divider()
    st.markdown("### 选择模型架构")
    st.caption("点击任意卡片，下方会生成对应的模型结构摘要")

    cols = st.columns(3)
    for i, m in enumerate(SUPPORTED_MODELS):
        meta = ARCH_META[m]
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"#### {c.MODEL_LABELS[m]}")
                st.caption(meta["subtitle"])
                st.write(meta["desc"])
                if st.button("查看结构摘要", key=f"pick_{m}", width="stretch"):
                    st.session_state["arch_detail"] = m

    detail = st.session_state.get("arch_detail")
    if detail:
        st.markdown("")
        _render_arch_summary(detail, n_features, n_targets)


def _start_training(
    models: list[str],
    epochs: int,
    lr: float,
    batch: int,
    n_det: int,
    optimizer: str = "adamw",
    weight_decay: float = 1e-5,
    scheduler: str = "plateau",
    ckpt_every: int = 5,
    resume: str | None = None,
) -> None:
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
        "--optimizer", optimizer,
        "--weight-decay", str(weight_decay),
        "--scheduler", scheduler,
        "--ckpt-every", str(ckpt_every),
        "--progress", str(c.PROGRESS_PATH),
        "--models", *models,
    ]
    if resume:
        cmd += ["--resume", resume]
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

    chosen_models = _render_sidebar()
    n_det_data = int(manifest.get("selected_detectors", 32))
    n_features = n_det_data + 5  # 流量通道 + 5 个日历特征
    n_targets = n_det_data

    st.info(
        f"真实数据：{manifest['full_name']}　"
        f"{manifest['time_start']} ~ {manifest['time_end']}　"
        f"单位：{manifest['unit']}　`is_real_data=true`",
        icon=":material/verified:",
    )

    # 断点续训：扫描已有中间断点文件
    ckpt_files = sorted(c.CKPT_DIR.glob("*_latest.pt")) if c.CKPT_DIR.exists() else []
    resume_options = ["自动匹配各模型最新断点"] + [f.name for f in ckpt_files]

    with st.form("train_form"):
        st.markdown("#### :material/settings: 训练超参数")
        row1 = st.columns(4)
        with row1[0]:
            epochs = st.number_input("训练轮数（Epochs）", min_value=1, max_value=200,
                                     value=30, step=1)
        with row1[1]:
            lr = st.number_input("学习率（Learning Rate）", min_value=1e-5, max_value=1e-1,
                                 value=1e-3, step=1e-4, format="%.4f")
        with row1[2]:
            batch = st.selectbox("Batch Size", [16, 32, 64, 128], index=2)
        with row1[3]:
            optimizer_label = st.selectbox("优化器（Optimizer）", list(OPTIMIZERS), index=0)

        row2 = st.columns(4)
        with row2[0]:
            weight_decay = st.number_input("权重衰减（Weight Decay）", min_value=0.0,
                                           max_value=0.1, value=1e-5, step=1e-5,
                                           format="%.5f")
        with row2[1]:
            scheduler_label = st.selectbox("学习率调度器", list(SCHEDULERS), index=0)
        with row2[2]:
            ckpt_every = st.selectbox(
                "Checkpoint 存盘间隔（轮）", [1, 5, 10, 20, 0], index=1,
                format_func=lambda v: "不保存" if v == 0 else f"每 {v} 轮",
            )
        with row2[3]:
            n_det = st.selectbox("参与训练检测器数", [16, 32], index=1)

        # 断点续训
        row3 = st.columns([1, 1.2, 2])
        with row3[0]:
            resume_on = st.checkbox(
                "断点续训", value=False,
                help="从已有断点继续训练；此时上方“训练轮数”按追加轮数计算",
            )
        with row3[1]:
            resume_choice = st.selectbox(
                "续训来源", resume_options, index=0, disabled=not resume_on,
            )
        with row3[2]:
            if ckpt_files:
                latest = ckpt_files[-1]
                stamp = time.strftime("%m-%d %H:%M", time.localtime(latest.stat().st_mtime))
                st.caption(
                    f"共 {len(ckpt_files)} 个断点，最近：{latest.name}（{stamp}，"
                    f"{latest.stat().st_size / 1024:.0f} KB）"
                )
            else:
                st.caption("暂无断点；训练时设置 Checkpoint 存盘间隔即可生成。")

        st.caption(
            "训练模型在左侧边栏勾选：" + (
                "、".join(c.MODEL_LABELS[m] for m in chosen_models) if chosen_models else "（未选择）"
            )
        )
        submitted = st.form_submit_button("开始训练", type="primary", icon=":material/play_arrow:")

    if submitted:
        if not chosen_models:
            st.warning("请在左侧边栏至少勾选一个模型。")
        elif _is_running():
            st.warning("已有训练任务在运行，请先停止或等待完成。")
        else:
            resume_arg = None
            if resume_on:
                if resume_choice.startswith("自动"):
                    resume_arg = "auto"
                elif len(chosen_models) != 1:
                    st.warning("指定具体断点文件时，只能同时勾选一个模型。")
                    return
                else:
                    resume_arg = str(c.CKPT_DIR / resume_choice)
            st.session_state.pop("done_figs", None)
            st.session_state["planned_models"] = chosen_models
            st.session_state["planned_epochs"] = epochs
            _start_training(
                chosen_models, int(epochs), float(lr), int(batch), int(n_det),
                optimizer=OPTIMIZERS[optimizer_label],
                weight_decay=float(weight_decay),
                scheduler=SCHEDULERS[scheduler_label],
                ckpt_every=int(ckpt_every),
                resume=resume_arg,
            )
            st.rerun()

    # 选择模型架构（侧边栏点击后展开）
    _render_arch_cards(n_features, n_targets)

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
