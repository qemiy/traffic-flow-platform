"""TS-4 城市交通流量预测平台 · 多页导航入口。

启动（在 ts4_traffic 目录下）：
    streamlit run app.py
或双击 run_demo.bat。

页面：数据集 / 训练 / 结果 / 预测
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="TS-4 交通流量预测平台",
    page_icon=":material/traffic:",
    layout="wide",
)

# 全局深色霓虹主题：背景、卡片、指标、按钮、侧边栏导航
st.markdown(
    """
<style>
/* ===== 背景：深蓝黑 + 双色光晕 ===== */
.stApp {
    background:
        radial-gradient(1100px 520px at 12% -8%, rgba(34,211,167,0.10) 0%, transparent 60%),
        radial-gradient(900px 500px at 96% -2%, rgba(56,189,248,0.09) 0%, transparent 55%),
        #0a0f1c;
}
[data-testid="stHeader"] { background: transparent; }

/* ===== 侧边栏 ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1727 0%, #080d18 100%);
    border-right: 1px solid rgba(148,163,184,0.08);
}

/* 侧边栏品牌标题（中文大标题 + 英文副标题） */
[data-testid="stSidebarNav"]::before {
    content: "交通流量预测平台";
    display: block;
    font-size: 1.72rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    line-height: 1.25;
    padding: 0.1rem 0.5rem 0.2rem 0.5rem;
    color: #eaf6ff;
    white-space: nowrap;
}
[data-testid="stSidebarNav"]::after {
    content: "Traffic Flow Prediction Platform";
    display: block;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.09em;
    padding: 0 0.5rem 1.0rem 0.5rem;
    color: rgba(148,163,184,0.7);
    text-transform: uppercase;
    white-space: nowrap;
}

/* 导航项在侧边栏内均匀铺开 */
[data-testid="stSidebarNavItems"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-evenly !important;
    min-height: 44vh !important;
    gap: 0.4rem !important;
}

/* 导航项：半透明渐变胶囊 */
[data-testid="stSidebarNavLink"] {
    padding: 0.6rem 0.75rem !important;
    border-radius: 999px !important;
    background: linear-gradient(100deg,
        rgba(34,211,167,0.20) 0%,
        rgba(56,189,248,0.20) 100%) !important;
    border: 1px solid rgba(94,234,212,0.10);
    transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebarNavLink"]:hover {
    background: linear-gradient(100deg,
        rgba(34,211,167,0.30) 0%,
        rgba(56,189,248,0.30) 100%) !important;
}
[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNavLink"] p {
    font-size: 1.06rem !important;
    font-weight: 500 !important;
}
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {
    font-size: 1.28rem !important;
}

/* 当前页：同款渐变但更亮，用边框区分 */
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: linear-gradient(100deg,
        rgba(34,211,167,0.34) 0%,
        rgba(56,189,248,0.34) 100%) !important;
    border: 1px solid rgba(94,234,212,0.45) !important;
    box-shadow: 0 8px 22px -12px rgba(34,211,167,0.55);
}
[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] p {
    color: #eaf6ff !important;
    font-weight: 700 !important;
}

/* ===== 页面标题：左侧霓虹竖条 ===== */
h1 {
    position: relative;
    padding-left: 18px !important;
    letter-spacing: -0.01em;
}
h1::before {
    content: "";
    position: absolute;
    left: 0; top: 18%;
    width: 5px; height: 64%;
    border-radius: 4px;
    background: linear-gradient(180deg, #22d3a7, #38bdf8);
    box-shadow: 0 0 14px rgba(34,211,167,0.55);
}

/* ===== 带边框容器 → 深色玻璃卡片 ===== */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg,
        rgba(34,211,167,0.12) 0%,
        rgba(56,189,248,0.08) 45%,
        rgba(20,28,48,0.20) 100%);
    border: 1px solid rgba(94,234,212,0.18);
    border-radius: 16px;
    backdrop-filter: blur(14px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.04), 0 14px 34px -26px rgba(0,0,0,0.9);
}

/* ===== 指标卡 ===== */
[data-testid="stMetric"] {
    background: linear-gradient(140deg,
        rgba(34,211,167,0.14) 0%,
        rgba(56,189,248,0.09) 55%,
        rgba(18,26,44,0.20) 100%);
    border: 1px solid rgba(94,234,212,0.20);
    border-radius: 16px;
    padding: 14px 18px;
    backdrop-filter: blur(12px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}
[data-testid="stMetricLabel"] p {
    font-size: 0.82rem !important;
    color: #93a4bd !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    color: #eaf6ff !important;
}

/* ===== 按钮 ===== */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 999px !important;
    font-weight: 600 !important;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-1px);
}
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(100deg, #22d3a7 0%, #38bdf8 100%) !important;
    color: #04121a !important;
    border: none !important;
    box-shadow: 0 10px 24px -12px rgba(34,211,167,0.8);
}

/* ===== 输入控件与表格 ===== */
[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input {
    border-radius: 12px !important;
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(94,234,212,0.12);
    border-radius: 14px;
    overflow: hidden;
}
[data-testid="stCode"] { border-radius: 14px; }

/* ===== 左上角 Logo ===== */
[data-testid="stSidebarLogo"] img,
[data-testid="stLogo"] img {
    height: auto !important;
    width: 280px !important;
    max-width: 100% !important;
    object-fit: contain;
}
[data-testid="stSidebarLogo"],
[data-testid="stLogo"] {
    background: transparent !important;
    padding-bottom: 0 !important;
    margin-bottom: 0 !important;
}

/* 压缩 Logo 与大标题之间的间距 */
[data-testid="stSidebarHeader"] {
    padding-bottom: 0 !important;
    margin-bottom: -0.55rem !important;
}
[data-testid="stSidebarNav"] {
    padding-top: 0 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# 左上角 Logo（透明底 PNG）
LOGO_PATH = Path(__file__).parent / "assets" / "logo.png"
if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH), size="large")

st.navigation(
    [
        st.Page("views/data_view.py", title="数据集", icon=":material/database:", default=True),
        st.Page("views/train_view.py", title="训练", icon=":material/model_training:"),
        st.Page("views/result_view.py", title="结果", icon=":material/insights:"),
        st.Page("views/predict_view.py", title="预测", icon=":material/online_prediction:"),
    ]
).run()
