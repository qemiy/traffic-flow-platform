"""项目全局配置。"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"

for _d in (DATA_DIR, OUT_DIR, CKPT_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    # 预测任务：用过去 1 小时（12 个 5 分钟点）预测未来 30 分钟（6 个点）
    seq_len: int = 12
    horizon: int = 6
    stride: int = 1

    # 模型
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    d_model: int = 64
    nhead: int = 4
    ff_dim: int = 128
    # TCN
    tcn_channels: tuple = (64, 64, 64, 64)
    tcn_kernel: int = 3
    # Informer（ProbSparse 注意力 + 编码器蒸馏 + 生成式解码器）
    informer_layers: int = 2
    informer_ff: int = 128
    prob_c: float = 5.0  # ProbSparse 采样系数 c*ln(L)

    # 训练
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 6
    seed: int = 42
    optimizer: str = "adamw"      # adamw / adam / sgd
    scheduler: str = "plateau"    # plateau / steplr / none
    ckpt_every: int = 5           # 每 N 轮保存一次中间权重，0 表示不保存

    # 数据切分（按时间顺序）
    train_ratio: float = 0.7
    val_ratio: float = 0.15

    # 数据源：真实 PeMS 流量（多检测器）
    data_source: str = "pems"

    # 真实数据：选取的连续检测器数量（PEMS04 共 307 个，本实验取前 32 个）
    n_detectors: int = 32
    # 以下为旧合成脚本遗留字段，仅 data.py（历史参考）使用，活跃入口不再引用
    sample_freq_sec: int = 300
    days: int = 59


# 支持的模型与数据源
SUPPORTED_MODELS = ("lstm", "gru", "transformer", "tcn", "informer")
SUPPORTED_SOURCES = ("pems", "nab")

CONFIG = Config()
