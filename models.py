"""时序预测模型：LSTM / GRU / Transformer / TCN / Informer。

统一接口：输入 (batch, seq_len, n_features)，输出 (batch, horizon, n_targets)。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from config import Config


class RNNForecaster(nn.Module):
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
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * n_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        y = self.head(out[:, -1, :])
        return y.view(-1, self.horizon, self.n_targets)


class TransformerForecaster(nn.Module):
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
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, horizon * n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.pos_emb[:, : x.size(1), :]
        h = self.encoder(h)
        y = self.head(h[:, -1, :])
        return y.view(-1, self.horizon, self.n_targets)


# ---------------------------------------------------------------------------
# TCN：膨胀因果卷积 + 残差连接
# ---------------------------------------------------------------------------
class _Chomp1d(nn.Module):
    """去掉因果卷积右侧的多余填充，保证输出长度与输入一致。"""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp] if self.chomp > 0 else x


class _TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.utils.parametrizations.weight_norm(
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
            ),
            _Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.utils.parametrizations.weight_norm(
                nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
            ),
            _Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.normal_(m.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNForecaster(nn.Module):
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
        layers = []
        in_ch = n_features
        for i, out_ch in enumerate(channels):
            layers.append(_TemporalBlock(in_ch, out_ch, kernel_size, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(in_ch, horizon * n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)  # (B, F, L)
        h = self.tcn(h)        # (B, C, L)
        h = h[:, :, -1]        # 取最后时刻 (B, C)
        y = self.head(h)
        return y.view(-1, self.horizon, self.n_targets)


# ---------------------------------------------------------------------------
# Informer：ProbSparse 注意力 + 编码器蒸馏 + 生成式解码器
# ---------------------------------------------------------------------------
class ProbSparseAttention(nn.Module):
    """Informer 的 ProbSparse 自注意力：仅对 top-u 个查询计算完整注意力，其余用 V 的均值。

    用采样 U=c·ln(L_k) 个 key 近似每个 query 的 QK 统计量来估计稀疏度得分。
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
        # 导出 ONNX 时置 True：用等间隔采样替代随机采样，保证计算图确定可导出
        self.export_mode = False

    def _split(self, x: torch.Tensor, b: int, l: int) -> torch.Tensor:
        return x.view(b, l, self.nhead, self.d_head).transpose(1, 2)  # (B, h, L, d)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = k.shape[1]
        Q = self._split(self.wq(q), b, lq)
        K = self._split(self.wk(k), b, lk)
        V = self._split(self.wv(v), b, lk)

        u = max(1, int(self.c * math.log(lk + 1)))
        u_q = min(lq, u)  # 选中参与完整注意力的 query 数量
        u_k = min(lk, u)  # 用于近似统计的采样 key 数量

        # 从 K 中采样 u_k 个 key（每个 query 共享同一批采样以节省内存）
        # 导出模式下改用等间隔采样，避免 torch.randint 无法转成 ONNX 算子
        if self.export_mode:
            step = max(1, lk // u_k)
            sample_idx = (torch.arange(u_k, device=K.device) * step).clamp(max=lk - 1)
        else:
            sample_idx = torch.randint(0, lk, (u_k,), device=K.device)
        K_s = K[:, :, sample_idx, :]  # (B, h, u_k, d)
        QK_s = torch.matmul(Q, K_s.transpose(-2, -1)) * self.scale  # (B, h, lq, u_k)
        score = QK_s.max(dim=-1).values - QK_s.mean(dim=-1)         # M(q, K) 近似
        top = score.topk(u_q, dim=-1).indices                       # (B, h, u_q)

        # 未选中的 query 用 V 的均值填充
        v_mean = V.mean(dim=2, keepdim=True)                        # (B, h, 1, d)
        out = v_mean.expand(b, self.nhead, lq, self.d_head).clone()

        # 对选中的 query 计算完整注意力
        d = self.d_head
        top_idx = top.unsqueeze(-1).expand(-1, -1, -1, d)            # (B, h, u_q, d)
        Q_top = Q.gather(2, top_idx)                                # (B, h, u_q, d)
        attn = torch.matmul(Q_top, K.transpose(-2, -1)) * self.scale
        attn = self.drop(attn.softmax(dim=-1))
        ctx = torch.matmul(attn, V)                                 # (B, h, u_q, d)
        out.scatter_(2, top_idx, ctx)

        out = out.transpose(1, 2).contiguous().view(b, lq, self.d_model)
        return self.out(out)


class _InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, ff_dim, dropout, c):
        super().__init__()
        self.attn = ProbSparseAttention(d_model, nhead, dropout, c)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.drop(self.attn(x, x, x)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class _DistillingLayer(nn.Module):
    """Informer 编码器中的蒸馏：1D 卷积 stride=2 减半序列长度，突出主要注意力。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm1d(d_model)
        self.act = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.act(self.norm(self.conv(h)))
        return h.transpose(1, 2)


class _InformerDecoderLayer(nn.Module):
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

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.drop(self.self_attn(x, x, x)))
        x = self.norm2(x + self.drop(self.cross_attn(x, memory, memory)))
        x = self.norm3(x + self.drop(self.ff(x)))
        return x


class InformerForecaster(nn.Module):
    """紧凑版 Informer：ProbSparse 自注意力 + 编码器蒸馏 + 生成式解码器 query。

    解码器采用 horizon 个可学习 query token（生成式解码），与编码器记忆做交叉注意力，
    一次性输出未来 horizon 个时间步。
    """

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
        self.enc_proj = nn.Linear(n_features, d_model)
        self.enc_pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.enc_pos, std=0.02)
        self.enc_layers = nn.ModuleList(
            [_InformerEncoderLayer(d_model, nhead, ff_dim, dropout, c) for _ in range(num_layers)]
        )
        self.distills = nn.ModuleList([_DistillingLayer(d_model) for _ in range(num_layers - 1)])
        # 生成式解码器：horizon 个可学习 query
        self.dec_tokens = nn.Parameter(torch.zeros(1, horizon, d_model))
        nn.init.trunc_normal_(self.dec_tokens, std=0.02)
        self.dec_layers = nn.ModuleList(
            [_InformerDecoderLayer(d_model, nhead, ff_dim, dropout, c) for _ in range(num_layers)]
        )
        self.head = nn.Linear(d_model, n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        h = self.enc_proj(x) + self.enc_pos[:, : x.size(1), :]
        for i, layer in enumerate(self.enc_layers):
            h = layer(h)
            if i < len(self.distills):
                h = self.distills[i](h)
        dec = self.dec_tokens.expand(b, -1, -1)
        for layer in self.dec_layers:
            dec = layer(dec, h)
        return self.head(dec)  # (B, horizon, n_targets)


# ---------------------------------------------------------------------------
# 模型工厂
# ---------------------------------------------------------------------------
def build_model(name: str, n_features: int, n_targets: int, cfg: Config) -> nn.Module:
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


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
