"""飞桨（PaddlePaddle）版时序预测模型：LSTM / GRU / Transformer / TCN / Informer。

与 PyTorch 版 models.py 结构一一对应，统一接口：
输入 (batch, seq_len, n_features) -> 输出 (batch, horizon, n_targets)。

说明：TCN 在 PyTorch 版使用 weight_norm，飞桨版改用普通 Conv1D + 小方差初始化
（weight_norm 为训练技巧，不改变拓扑），其余结构保持一致。
"""
from __future__ import annotations

import math

import paddle
import paddle.nn as nn

from config import Config


class RNNForecaster(nn.Layer):
    """LSTM / GRU 直接多步输出：用最后时刻隐状态一次性回归未来 horizon 个点。"""

    def __init__(
        self,
        n_features: int,
        n_targets: int,
        horizon: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        cell: str = "lstm",
    ):
        super().__init__()
        self.n_targets = n_targets
        self.horizon = horizon
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            time_major=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, horizon * n_targets)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        out, _ = self.rnn(x)
        y = self.head(self.drop(out[:, -1, :]))
        return paddle.reshape(y, [-1, self.horizon, self.n_targets])


class TransformerForecaster(nn.Layer):
    """小型 Transformer 编码器：输入投影 + 位置编码 + 最后时刻特征回归。"""

    def __init__(
        self,
        n_features: int,
        n_targets: int,
        horizon: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
        max_len: int = 64,
    ):
        super().__init__()
        self.n_targets = n_targets
        self.horizon = horizon
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb = self.create_parameter(
            shape=[1, max_len, d_model],
            default_initializer=nn.initializer.TruncatedNormal(std=0.02),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            normalize_before=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, horizon * n_targets)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        h = self.input_proj(x) + self.pos_emb[:, : x.shape[1], :]
        h = self.encoder(h)
        y = self.head(h[:, -1, :])
        return paddle.reshape(y, [-1, self.horizon, self.n_targets])


# ---------------------------------------------------------------------------
# TCN：膨胀因果卷积 + 残差连接
# ---------------------------------------------------------------------------
class _Chomp1d(nn.Layer):
    """去掉因果卷积右侧的多余填充，保证输出长度与输入一致。"""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        return x[:, :, :-self.chomp] if self.chomp > 0 else x


class _TemporalBlock(nn.Layer):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1D(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.chomp1 = _Chomp1d(pad)
        self.conv2 = nn.Conv1D(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.chomp2 = _Chomp1d(pad)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.downsample = nn.Conv1D(in_ch, out_ch, 1) if in_ch != out_ch else None
        init = nn.initializer.Normal(std=0.01)
        init(self.conv1.weight)
        init(self.conv2.weight)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        out = self.drop(self.relu(self.chomp1(self.conv1(x))))
        out = self.drop(self.relu(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNForecaster(nn.Layer):
    """TCN 预测器：堆叠膨胀因果卷积块，取最后时刻特征回归多步输出。"""

    def __init__(
        self,
        n_features: int,
        n_targets: int,
        horizon: int,
        channels=(64, 64, 64, 64),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_targets = n_targets
        self.horizon = horizon
        blocks = []
        in_ch = n_features
        for i, out_ch in enumerate(channels):
            blocks.append(_TemporalBlock(in_ch, out_ch, kernel_size, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.LayerList(blocks)
        self.head = nn.Linear(in_ch, horizon * n_targets)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        h = paddle.transpose(x, [0, 2, 1])  # (B, F, L)
        for block in self.tcn:
            h = block(h)
        h = h[:, :, -1]                     # 取最后时刻 (B, C)
        y = self.head(h)
        return paddle.reshape(y, [-1, self.horizon, self.n_targets])


# ---------------------------------------------------------------------------
# Informer：ProbSparse 注意力 + 编码器蒸馏 + 生成式解码器
# ---------------------------------------------------------------------------
class ProbSparseAttention(nn.Layer):
    """Informer 的 ProbSparse 自注意力（飞桨实现）。

    用采样 U=c·ln(L_k) 个 key 估计每个 query 的稀疏度得分，仅对 top-u 个 query
    计算完整注意力，其余用 V 的均值填充。
    """

    def __init__(self, d_model: int, nhead: int, dropout: float, c: float = 5.0):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.c = c
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.scale = self.d_head**-0.5

    def _split(self, x: paddle.Tensor, b: int, l: int) -> paddle.Tensor:
        x = paddle.reshape(x, [b, l, self.nhead, self.d_head])
        return paddle.transpose(x, [0, 2, 1, 3])  # (B, h, L, d)

    def forward(self, q: paddle.Tensor, k: paddle.Tensor, v: paddle.Tensor) -> paddle.Tensor:
        b, lq = q.shape[0], q.shape[1]
        lk = k.shape[1]
        Q = self._split(self.wq(q), b, lq)
        K = self._split(self.wk(k), b, lk)
        V = self._split(self.wv(v), b, lk)

        u = max(1, int(self.c * math.log(lk + 1)))
        u_q = min(lq, u)
        u_k = min(lk, u)

        # 采样 u_k 个 key，估计稀疏度得分
        sample_idx = paddle.randint(0, lk, [u_k], dtype="int64")
        K_s = paddle.gather(K, sample_idx, axis=2)             # (B, h, u_k, d)
        QK_s = paddle.matmul(Q, K_s, transpose_y=True) * self.scale
        score = QK_s.max(axis=-1) - QK_s.mean(axis=-1)          # (B, h, lq)
        top = paddle.topk(score, k=u_q, axis=-1)[1]             # (B, h, u_q)

        v_mean = V.mean(axis=2, keepdim=True)                   # (B, h, 1, d)
        out = paddle.expand(v_mean, [b, self.nhead, lq, self.d_head])

        d = self.d_head
        top_idx = paddle.expand(paddle.unsqueeze(top, -1), [b, self.nhead, u_q, d])
        Q_top = paddle.take_along_axis(Q, top_idx, axis=2)      # (B, h, u_q, d)
        attn = paddle.matmul(Q_top, K, transpose_y=True) * self.scale
        attn = self.drop(nn.functional.softmax(attn, axis=-1))
        ctx = paddle.matmul(attn, V)                            # (B, h, u_q, d)
        out = paddle.put_along_axis(out, top_idx, ctx, axis=2)

        out = paddle.transpose(out, [0, 2, 1, 3])
        out = paddle.reshape(out, [b, lq, self.d_model])
        return self.out(out)


class _InformerEncoderLayer(nn.Layer):
    def __init__(self, d_model, nhead, ff_dim, dropout, c):
        super().__init__()
        self.attn = ProbSparseAttention(d_model, nhead, dropout, c)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        x = self.norm1(x + self.drop(self.attn(x, x, x)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class _DistillingLayer(nn.Layer):
    """Informer 编码器中的蒸馏：1D 卷积 stride=2 减半序列长度。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.conv = nn.Conv1D(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm1D(d_model)
        self.act = nn.ELU()

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        h = paddle.transpose(x, [0, 2, 1])
        h = self.act(self.norm(self.conv(h)))
        return paddle.transpose(h, [0, 2, 1])


class _InformerDecoderLayer(nn.Layer):
    def __init__(self, d_model, nhead, ff_dim, dropout, c):
        super().__init__()
        self.self_attn = ProbSparseAttention(d_model, nhead, dropout, c)
        self.cross_attn = ProbSparseAttention(d_model, nhead, dropout, c)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: paddle.Tensor, memory: paddle.Tensor) -> paddle.Tensor:
        x = self.norm1(x + self.drop(self.self_attn(x, x, x)))
        x = self.norm2(x + self.drop(self.cross_attn(x, memory, memory)))
        x = self.norm3(x + self.drop(self.ff(x)))
        return x


class InformerForecaster(nn.Layer):
    """紧凑版 Informer：ProbSparse 自注意力 + 编码器蒸馏 + 生成式解码器 query。"""

    def __init__(
        self,
        n_features: int,
        n_targets: int,
        horizon: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
        c: float = 5.0,
        max_len: int = 64,
    ):
        super().__init__()
        self.n_targets = n_targets
        self.horizon = horizon
        self.d_model = d_model
        self.enc_proj = nn.Linear(n_features, d_model)
        self.enc_pos = self.create_parameter(
            shape=[1, max_len, d_model],
            default_initializer=nn.initializer.TruncatedNormal(std=0.02),
        )
        self.enc_layers = nn.LayerList(
            [_InformerEncoderLayer(d_model, nhead, ff_dim, dropout, c) for _ in range(num_layers)]
        )
        self.distills = nn.LayerList([_DistillingLayer(d_model) for _ in range(num_layers - 1)])
        self.dec_tokens = self.create_parameter(
            shape=[1, horizon, d_model],
            default_initializer=nn.initializer.TruncatedNormal(std=0.02),
        )
        self.dec_layers = nn.LayerList(
            [_InformerDecoderLayer(d_model, nhead, ff_dim, dropout, c) for _ in range(num_layers)]
        )
        self.head = nn.Linear(d_model, n_targets)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        b = x.shape[0]
        h = self.enc_proj(x) + self.enc_pos[:, : x.shape[1], :]
        for i, layer in enumerate(self.enc_layers):
            h = layer(h)
            if i < len(self.distills):
                h = self.distills[i](h)
        dec = paddle.expand(self.dec_tokens, [b, self.horizon, self.d_model])
        for layer in self.dec_layers:
            dec = layer(dec, h)
        return self.head(dec)  # (B, horizon, n_targets)


# ---------------------------------------------------------------------------
# 模型工厂
# ---------------------------------------------------------------------------
def build_model(name: str, n_features: int, n_targets: int, cfg: Config) -> nn.Layer:
    name = name.lower()
    if name in ("lstm", "gru"):
        return RNNForecaster(
            n_features=n_features,
            n_targets=n_targets,
            horizon=cfg.horizon,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            cell=name,
        )
    if name == "transformer":
        return TransformerForecaster(
            n_features=n_features,
            n_targets=n_targets,
            horizon=cfg.horizon,
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.num_layers,
            ff_dim=cfg.ff_dim,
            dropout=cfg.dropout,
            max_len=max(64, cfg.seq_len + 8),
        )
    if name == "tcn":
        return TCNForecaster(
            n_features=n_features,
            n_targets=n_targets,
            horizon=cfg.horizon,
            channels=cfg.tcn_channels,
            kernel_size=cfg.tcn_kernel,
            dropout=cfg.dropout,
        )
    if name == "informer":
        return InformerForecaster(
            n_features=n_features,
            n_targets=n_targets,
            horizon=cfg.horizon,
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.informer_layers,
            ff_dim=cfg.informer_ff,
            dropout=cfg.dropout,
            c=cfg.prob_c,
            max_len=max(64, cfg.seq_len + 8),
        )
    raise ValueError(f"未知模型: {name}")


def count_parameters(model: nn.Layer) -> int:
    return sum(int(p.size) for p in model.parameters() if not p.stop_gradient)
