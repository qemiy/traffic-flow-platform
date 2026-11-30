# TS-4 城市交通流量预测（真实数据版）

基于 **真实 PeMS 观测数据** 的多步交通流量预测：用历史 60 分钟（12 个 5 分钟点）预测未来 30 分钟（6 个 5 分钟点），对比 LSTM / GRU / Transformer / TCN / Informer 五种模型。

> ⚠️ **数据真实性声明**：本工程的最终实验结果（`outputs/metrics.json`、`outputs/figures/`、模型权重）全部来自真实测量数据。早期使用自动生成合成数据的产物已整体归档到 `outputs/legacy_synthetic/`，**不会**被新实验覆盖或混用。任何地方都不得把合成结果描述为真实实验结果。

---

## 一、数据集（真实测量值）

| 项目 | 内容 |
| --- | --- |
| 数据集全名 | **PEMS04 (Caltrans PeMS District 4)** |
| 原始下载地址 | https://raw.githubusercontent.com/XDZhelheim/STAEformer/main/data/PEMS04/data.npz |
| 来源仓库 | https://github.com/XDZhelheim/STAEformer |
| 原始权威机构 | Caltrans PeMS https://pems.dot.ca.gov/ |
| 采集地区 | 美国加州旧金山湾区（San Francisco Bay Area） |
| 时间范围 | **2018-01-01 00:00:00 ~ 2018-02-28 23:55:00**（59 天） |
| 检测器数量 | 原始 307 个；本实验选取连续 **32** 个（`detector_offset=0`，索引 0–31） |
| 采样周期 | **5 分钟**（每天 288 个点，共 16992 个时间步） |
| 使用特征 | 仅 `flow`（车流量）通道，单位 **辆/5 分钟** |
| 原始特征 | `[flow, occupancy, speed]`，形状 `(16992, 307, 3)` |

数据文件保存于 `data/raw/PEMS04_data.npz`，完整溯源与核验信息见 `data/data_manifest.json`（含 SHA256、缺失值比例、异常截断数、训练/验证/测试时间范围、`is_real_data: true`、`synthetic: false`）。

> 如官方 Caltrans PeMS 下载需要登录 / API Token / 人工验证，程序会**停止并报错**，不会自行生成数据。当前使用的公开镜像可匿名下载，无需登录。

---

## 二、环境安装

要求 Python 3.10+（推荐 3.12）。在项目根目录（`ts4_traffic/`）执行：

```bat
REM 创建并激活虚拟环境（Windows）
python -m venv ..\.venv
..\.venv\Scripts\activate

REM 安装依赖
pip install -r requirements.txt
```

主要依赖：`torch`（CPU 版即可）、`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`scipy`、`streamlit`。

---

## 三、下载真实数据

```bat
..\.venv\Scripts\python.exe download_real_data.py PEMS04
```

脚本会下载 `data/raw/PEMS04_data.npz`，校验其为真实 npz（非 Git-LFS 指针、非空），计算 SHA256，并写入 `data/raw/PEMS04_fileinfo.json`。下载失败会以退出码 2 终止，并提示需要手动提供的文件路径——**不会**生成合成数据。

也可下载 PEMS08：`download_real_data.py PEMS08`。

---

## 四、训练

### 一键脚本（推荐，Windows）

双击 `run_train.bat`，或在 `ts4_traffic/` 目录执行：

```bat
run_train.bat
```

脚本会自动：下载真实数据 → 运行全部 5 个模型 → 实时打印 epoch / 训练损失 / 验证 MAE / 最佳结果 / 早停信息 → 同时把完整输出写入 `outputs/logs/run_real.log`。

### 命令行

```bat
REM 训练全部 5 个模型（默认 PEMS04，32 个连续检测器）
..\.venv\Scripts\python.exe run_experiments.py --dataset PEMS04 --n-detectors 32

REM 只训练部分模型、指定 epoch
..\.venv\Scripts\python.exe run_experiments.py --models lstm gru informer --epochs 20

REM 训练单个模型
..\.venv\Scripts\python.exe train.py --model informer --dataset PEMS04 --n-detectors 32 --epochs 30
```

终端与日志开头会打印：实际数据文件路径、SHA256、时间范围、采样间隔、单位，以及 **“真实数据 ✓ is_real_data=true synthetic=false”** 标识。

产物：
- `outputs/metrics.json` —— 各模型测试集 MAE / RMSE / MAPE（仅真实数据）
- `outputs/figures/` —— `predictions.png`、`model_comparison.png`、`error_by_horizon.png`、`per_detector_mae.png`、`loss_curves.png` 等
- `outputs/checkpoints/<model>.pt` —— 各模型权重
- `data/data_manifest.json` —— 数据溯源清单
- `outputs/logs/run_real.log` —— 完整训练日志

---

## 五、推理

```bat
..\.venv\Scripts\python.exe inference.py --model gru --dataset PEMS04 --n-detectors 32 --save outputs\preds_gru.csv
```

加载真实权重，在真实测试集上预测，输出整体指标与分步长 MAE，可选保存预测 CSV。

---

## 六、启动可视化平台

### 一键脚本（推荐）

双击 `run_demo.bat`，或：

```bat
run_demo.bat
```

若未检测到权重会自动先调用 `run_train.bat` 完成训练，然后在本机浏览器打开平台（默认 http://127.0.0.1:8501）。

### 命令行

```bat
..\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

平台为四个页面（左侧导航）：

| 页面 | 功能 |
| --- | --- |
| **数据集** | 真实 PeMS04 溯源信息（来源/地区/SHA256/时间范围/单位/缺失值），按检测器多选、时间范围、聚合粒度（5 分钟/15 分钟/30 分钟/1 小时）绘制流量曲线；可「刷新数据」或开启「自动刷新」（2/5/10/30 秒轮询数据文件），附区间统计、数据明细与 `data_manifest.json` |
| **训练** | 勾选模型、拖动**训练轮数（epoch）**、选择学习率 / Batch size / 检测器数；点「开始训练」后实时显示当前模型、Epoch、训练 MSE、验证 MAE、早停提示、整体进度条、验证 MAE 与训练 MSE 实时曲线、已完成模型指标表；完成后自动加载损失曲线与预测图，可跳转结果页 / 预测页 |
| **结果** | 读取 `outputs/metrics.json`（校验 `is_real_data=true`），展示最佳模型、MAE/RMSE/MAPE 对比表与柱状图、分步长 MAE、高峰/平峰 MAE，以及 5 张图表的标签页 |
| **预测** | 选择模型 / 检测器 / 日期 / 起始时刻，查看历史 60 分钟 + 未来 30 分钟预测与真实值对比图、当前窗口与整体指标、分步长预测表格 |

训练页实现方式：界面用 `subprocess` 启动 `run_experiments.py --progress ...`，训练每轮向 `outputs/logs/train_progress.jsonl` 追加一条 JSON 事件（`run_start / model_start / epoch / model_end / done`），界面每 2 秒轮询并实时作图；终端日志同时写入 `outputs/logs/run_real.log`。所有页面只加载真实数据与真实权重，缺失时明确提示，不回退合成数据。

---

## 七、飞桨（PaddlePaddle）版本

除 PyTorch 实现外，本项目提供**结构等价的飞桨实现**，用于在飞桨框架下完成同一实验，两者结果可直接对照。

| 项目 | PyTorch 版 | 飞桨版 |
| --- | --- | --- |
| 模型 | `models.py` | `models_paddle.py` |
| 训练 | `train.py` | `train_paddle.py` |
| 实验入口 | `run_experiments.py` | `run_experiments_paddle.py` |
| 推理 | `inference.py` | `inference_paddle.py` |
| 权重 | `outputs/checkpoints/*.pt` | `outputs_paddle/checkpoints/*.pdparams` |
| 指标 | `outputs/metrics.json` | `outputs_paddle/metrics_paddle.json` |
| 图表 | `outputs/figures/` | `outputs_paddle/figures/` |

数据管线（`data_real.py` / `dataset.py` / `features.py`）与评估（`baselines.py` / `evaluate.py`）为框架无关的 numpy 实现，两版**共用完全相同的真实数据与滑窗**,确保对照公平。

### 安装飞桨

```bat
..\.venv\Scripts\python.exe -m pip install paddlepaddle -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 训练 / 推理

```bat
REM 一键（自动检查并安装飞桨，然后全量训练）
run_paddle.bat

REM 或手动
..\.venv\Scripts\python.exe run_experiments_paddle.py --dataset PEMS04 --n-detectors 32
..\.venv\Scripts\python.exe inference_paddle.py --model transformer
```

训练日志：`outputs_paddle/logs/run_paddle.log`；结束后会打印 **PyTorch vs Paddle 的 MAE 对照表**。

> 实现差异说明：TCN 在 PyTorch 版使用 `weight_norm`，飞桨版改用普通 `Conv1D` + 小方差初始化（不改变网络拓扑，参数量差 512）。其余模型结构与超参完全一致。

---

## 八、目录结构

```
ts4_traffic/
├── data/
│   ├── raw/                    # 真实 npz 原始文件 + fileinfo
│   ├── PEMS04_clean.csv        # 清洗后的真实宽表（timestamp + 检测器列）
│   ├── data_manifest.json      # 数据溯源与核验清单（is_real_data=true）
│   └── legacy_synthetic/       # 旧的合成数据 CSV（仅存档，不再使用）
├── outputs/                    # PyTorch 版产物
│   ├── metrics.json            # 真实数据实验指标
│   ├── figures/                # 真实数据生成的图表
│   ├── checkpoints/            # 真实数据训练的权重
│   ├── logs/run_real.log       # 真实训练完整日志
│   └── legacy_synthetic/       # 旧的合成产物（指标/权重/图表/日志），仅存档
├── outputs_paddle/             # 飞桨版产物（结构同上，不覆盖 PyTorch 结果）
│   ├── metrics_paddle.json
│   ├── figures/
│   ├── checkpoints/*.pdparams
│   └── logs/run_paddle.log
├── config.py                   # 全局超参
├── data_real.py                # 真实数据加载/清洗/manifest/真实性硬门槛
├── download_real_data.py       # 真实数据下载与校验
├── dataset.py                  # 滑窗构造 + 按时间切分（无泄漏）
├── features.py                 # 时间特征
├── models.py                   # PyTorch 版 5 种模型
├── train.py                    # PyTorch 训练/推理循环 + 单模型 CLI
├── run_experiments.py          # PyTorch 全量实验编排（真实数据）
├── inference.py                # PyTorch 测试集推理评估
├── models_paddle.py            # 飞桨版 5 种模型
├── train_paddle.py             # 飞桨训练/推理循环
├── run_experiments_paddle.py   # 飞桨全量实验编排
├── inference_paddle.py         # 飞桨测试集推理
├── run_ablation.py             # 消融实验（真实数据）
├── baselines.py / evaluate.py  # 基线与评估绘图（框架无关）
├── app.py                      # 平台入口（Streamlit 多页导航）
├── views/                      # 平台页面
│   ├── common.py               # 共享数据/权重加载与缓存
│   ├── data_view.py            # 数据集页
│   ├── train_view.py           # 训练页（启动训练 + 实时可视化）
│   ├── result_view.py          # 结果页
│   └── predict_view.py         # 预测页
├── run_train.bat / run_demo.bat / run_paddle.bat  # Windows 一键脚本
├── requirements.txt
└── README.md
```


> `data.py` 保留作历史参考，其中的 `generate_synthetic` / `prepare_dataframe` **不再被任何训练/推理/Demo 入口调用**；所有活跃入口均使用 `data_real.py`。

---

## 九、复现说明

1. 固定随机种子 `seed=42`，标准化仅用训练集统计量，验证/测试与训练间留出 `horizon` 间隔避免滑窗泄漏。
2. 所有指标在**原始单位（辆/5 分钟）**上计算。
3. 最终报告与图表**只能引用** `outputs/metrics.json`（真实数据生成）。旧的合成指标在 `outputs/legacy_synthetic/` 中，不得引用。
