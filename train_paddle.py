"""飞桨（PaddlePaddle）版训练与推理循环。

与 PyTorch 版 train.py 对齐：MSE 损失、AdamW、验证集 MAE 早停、ReduceOnPlateau、梯度裁剪 1.0。
数据仍复用 PyTorch 前的 numpy 管线（data_real / dataset / features），保证两种框架输入完全一致。
"""
from __future__ import annotations

import random

import numpy as np
import paddle

from config import Config

paddle.set_device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def _batches(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool):
    """按 numpy 索引切分小批次，返回飞桨张量，避免 DataLoader 额外开销。"""
    n = len(x)
    idx = np.arange(n)
    if shuffle:
        np.random.shuffle(idx)
    for s in range(0, n, batch_size):
        b = idx[s:s + batch_size]
        yield paddle.to_tensor(x[b]), paddle.to_tensor(y[b])


@paddle.no_grad()
def predict(model: paddle.nn.Layer, x: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x), batch_size):
        xb = paddle.to_tensor(x[s:s + batch_size])
        out.append(model(xb).numpy())
    return np.concatenate(out, axis=0)


@paddle.no_grad()
def _eval_mae(model: paddle.nn.Layer, x: np.ndarray, y: np.ndarray, batch_size: int) -> float:
    model.eval()
    total, count = 0.0, 0
    for s in range(0, len(x), batch_size):
        xb = paddle.to_tensor(x[s:s + batch_size])
        yb = paddle.to_tensor(y[s:s + batch_size])
        pred = model(xb)
        total += float(paddle.abs(pred - yb).sum())
        count += int(yb.size)
    return total / max(count, 1)


def train_model(
    model: paddle.nn.Layer,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    cfg: Config,
) -> tuple[paddle.nn.Layer, dict]:
    """训练 + 早停。监控验证集 MAE（标准化空间），返回最佳权重。"""
    criterion = paddle.nn.MSELoss()
    scheduler = paddle.optimizer.lr.ReduceOnPlateau(
        learning_rate=cfg.lr, mode="min", factor=0.5, patience=2
    )
    optimizer = paddle.optimizer.AdamW(
        learning_rate=scheduler,
        parameters=model.parameters(),
        weight_decay=cfg.weight_decay,
    )

    history = {"train_loss": [], "val_mae": []}
    best_mae = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bad_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in _batches(train_x, train_y, cfg.batch_size, shuffle=True):
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            paddle.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.clear_grad()
            running += float(loss) * len(xb)
            seen += len(xb)
        train_loss = running / max(seen, 1)

        val_mae = _eval_mae(model, val_x, val_y, cfg.batch_size)
        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_mae)
        scheduler.step(val_mae)
        print(f"  epoch {epoch:02d} | train_mse {train_loss:.5f} | val_mae {val_mae:.5f}")

        if val_mae < best_mae - 1e-6:
            best_mae = val_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"  早停于第 {epoch} 轮（最佳 val_mae={best_mae:.5f}）")
                break

    model.set_state_dict(best_state)
    history["best_val_mae"] = best_mae
    return model, history
