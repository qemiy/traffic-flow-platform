"""TS-4 城市交通流量预测平台 · 多页导航入口。

启动（在 ts4_traffic 目录下）：
    streamlit run app.py
或双击 run_demo.bat。

页面：数据集 / 训练 / 结果 / 预测
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="TS-4 交通流量预测平台",
    page_icon=":material/traffic:",
    layout="wide",
)

st.navigation(
    [
        st.Page("views/data_view.py", title="数据集", icon=":material/database:", default=True),
        st.Page("views/train_view.py", title="训练", icon=":material/model_training:"),
        st.Page("views/result_view.py", title="结果", icon=":material/insights:"),
        st.Page("views/predict_view.py", title="预测", icon=":material/online_prediction:"),
    ]
).run()
