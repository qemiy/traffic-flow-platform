"""模型训练与推理。"""
from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import Config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def _eval_mae(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    for xb, yb in loader:
        pred = model(xb.to(device))
        total += torch.abs(pred - yb.to(device)).sum().item()
        count += yb.numel()
    return total / max(count, 1)


def _build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """按配置构造优化器：adamw / adam / sgd。"""
    name = (cfg.optimizer or "adamw").lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay
        )
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config):
    """按配置构造学习率调度器：plateau / steplr / none。"""
    name = (cfg.scheduler or "plateau").lower()
    if name == "steplr":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, cfg.epochs // 3), gamma=0.5
        )
    if name == "none":
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    device: torch.device,
    on_epoch=None,
    ckpt_path=None,
    resume_path=None,
) -> tuple[nn.Module, dict]:
    """训练 + 早停。指标监控用验证集 MAE（标准化空间），返回最佳权重。

    on_epoch: 可选回调，每轮结束收到 dict(epoch, train_loss, val_mae,
              best_val_mae, early_stop)，供训练界面做实时可视化。
    ckpt_path: 可选中间权重路径，按 cfg.ckpt_every 的间隔存盘。
    resume_path: 可选断点文件；加载后从已完成轮次继续，cfg.epochs 视为追加轮数。
    """
    criterion = nn.MSELoss()
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    history = {"train_loss": [], "val_mae": []}
    best_mae = float("inf")
    bad_epochs = 0
    start_epoch = 1

    # 断点续训：恢复权重、优化器、调度器与训练进度
    if resume_path:
        rp = Path(resume_path)
        if not rp.exists():
            raise FileNotFoundError(f"断点文件不存在: {rp}")
        ckpt = torch.load(rp, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if ckpt.get("optimizer"):
                optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scheduler") and scheduler is not None:
                try:
                    scheduler.load_state_dict(ckpt["scheduler"])
                except Exception:
                    pass
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_mae = float(ckpt.get("best_mae", float("inf")))
            bad_epochs = int(ckpt.get("bad_epochs", 0))
            history = ckpt.get("history", history)
            print(f"  断点续训：已完成 {start_epoch - 1} 轮，"
                  f"best_val_mae={best_mae:.5f}，追加 {cfg.epochs} 轮")
        else:
            # 兼容早期只存 state_dict 的断点
            model.load_state_dict(ckpt)
            print(f"  断点续训：已加载旧格式权重（仅模型参数），追加 {cfg.epochs} 轮")

    best_state = copy.deepcopy(model.state_dict())
    end_epoch = start_epoch + cfg.epochs

    for epoch in range(start_epoch, end_epoch):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += loss.item() * len(xb)
        train_loss = running / len(train_loader.dataset)

        val_mae = _eval_mae(model, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_mae)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_mae)
            else:
                scheduler.step()

        improved = val_mae < best_mae - 1e-6
        if improved:
            best_mae, best_state, bad_epochs = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
        early_stop = bad_epochs >= cfg.patience

        print(f"  epoch {epoch:02d} | train_mse {train_loss:.5f} | val_mae {val_mae:.5f}"
              f" | best {best_mae:.5f}")
        if ckpt_path and cfg.ckpt_every and epoch % cfg.ckpt_every == 0:
            # 保存完整训练状态，供后续断点续训
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch,
                "best_mae": best_mae,
                "bad_epochs": bad_epochs,
                "history": history,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, ckpt_path)
            print(f"  断点已保存（第 {epoch} 轮）: {ckpt_path}")
        if on_epoch is not None:
            on_epoch({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "best_val_mae": best_mae,
                "early_stop": early_stop,
            })

        if early_stop:
            print(f"  早停于第 {epoch} 轮（最佳 val_mae={best_mae:.5f}）")
            break

    model.load_state_dict(best_state)
    history["best_val_mae"] = best_mae
    return model, history


# ---------------------------------------------------------------------------
# 命令行入口：python train.py --model gru [--dataset PEMS04] [--epochs 30]
# 仅使用真实数据；真实文件缺失会报错停止。
# ---------------------------------------------------------------------------
def _parse_train_args():
    import argparse

    p = argparse.ArgumentParser(description="训练单个流量预测模型（真实数据）")
    p.add_argument("--model", default="gru", help="lstm/gru/transformer/tcn/informer")
    p.add_argument("--dataset", default="PEMS04", choices=("PEMS04", "PEMS08"))
    p.add_argument("--n-detectors", type=int, default=32)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--ckpt", default=None, help="权重保存路径，默认 outputs/checkpoints/<model>.pt")
    return p.parse_args()


if __name__ == "__main__":
    import numpy as np
    import torch

    from config import CONFIG, CKPT_DIR, SUPPORTED_MODELS
    from data_real import prepare_real_dataframe
    from dataset import build_dataset
    from evaluate import compute_metrics
    from models import build_model, count_parameters

    args = _parse_train_args()
    if args.model not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型 {args.model}，可选 {SUPPORTED_MODELS}")
    if args.epochs:
        CONFIG.epochs = args.epochs
    set_seed(CONFIG.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"  训练模型 {args.model} | 数据集 {args.dataset} | 真实数据 ✓")
    print("=" * 72)

    df, manifest = prepare_real_dataframe(args.dataset, args.n_detectors)
    print(f"  数据: {manifest['raw_file']}")
    print(f"  时间: {manifest['time_start']} ~ {manifest['time_end']}  单位: {manifest['unit']}")
    data = build_dataset(df, CONFIG)
    tr = data["splits"]["train"]
    va = data["splits"]["val"]
    te = data["splits"]["test"]

    train_loader = make_loader(tr["x"], tr["y"], CONFIG.batch_size, shuffle=True)
    val_loader = make_loader(va["x"], va["y"], CONFIG.batch_size, shuffle=False)
    test_loader = make_loader(te["x"], te["y"], CONFIG.batch_size, shuffle=False)

    model = build_model(args.model, data["n_features"], data["n_det"], CONFIG).to(device)
    print(f"参数量: {count_parameters(model):,}")
    model, _ = train_model(model, train_loader, val_loader, CONFIG, device)

    ckpt = args.ckpt or str(CKPT_DIR / f"{args.model}.pt")
    torch.save(model.state_dict(), ckpt)
    print(f"权重已保存: {ckpt}")

    n_det = data["n_det"]
    pred_scaled = predict(model, test_loader, device)
    pred = data["scaler"].inverse_transform(pred_scaled.reshape(-1, n_det)).reshape(pred_scaled.shape)
    m = compute_metrics(te["y_raw"], pred.astype(np.float32))
    print(f"测试集: MAE={m['MAE']}, RMSE={m['RMSE']}, MAPE={m['MAPE(%)']}%")
