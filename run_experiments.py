"""一键跑通实验：基线 + LSTM / GRU / Transformer / TCN / Informer，输出指标与图表。

仅使用真实交通数据（PEMS04 / PEMS08）。若真实数据缺失会报错停止，不会回退到合成数据。

用法（在 ts4_traffic 目录下执行）：
    python run_experiments.py                          # 默认 PEMS04，32 个连续检测器
    python run_experiments.py --models lstm gru tcn informer --epochs 15
    python run_experiments.py --dataset PEMS08 --n-detectors 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import CONFIG, CKPT_DIR, FIG_DIR, OUT_DIR, SUPPORTED_MODELS
from data_real import prepare_real_dataframe, MANIFEST_PATH
from dataset import augment_windows, build_dataset, describe_dataset
from baselines import naive_predictions
from evaluate import (
    MODEL_LABELS,
    compute_metrics,
    per_detector_mae,
    per_horizon_mae,
    per_period_metrics,
    plot_error_by_horizon,
    plot_loss_curves,
    plot_model_comparison,
    plot_per_detector,
    plot_predictions,
    save_json,
)
from models import build_model, count_parameters
from train import make_loader, predict, set_seed, train_model

# 训练平台实时进度流：每行一个 JSON 事件，供界面轮询展示
_PROGRESS = None


def set_progress(path: str | None) -> None:
    global _PROGRESS
    if path:
        _PROGRESS = open(path, "w", encoding="utf-8")


def emit(**event) -> None:
    """写一条进度事件并立即刷盘（界面靠它做实时可视化）。"""
    if _PROGRESS is None:
        return
    _PROGRESS.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False) + "\n")
    _PROGRESS.flush()


def parse_args():
    parser = argparse.ArgumentParser(description="TS-4 城市交通流量预测（真实数据）")
    parser.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS),
                        help=f"可选: {', '.join(SUPPORTED_MODELS)}")
    parser.add_argument("--dataset", default="PEMS04", choices=("PEMS04", "PEMS08"),
                        help="真实数据集（默认 PEMS04）")
    parser.add_argument("--n-detectors", type=int, default=32,
                        help="选取的连续检测器数量")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--optimizer", default=None, choices=("adamw", "adam", "sgd"),
                        help="优化器（默认取 config 中的 adamw）")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="权重衰减")
    parser.add_argument("--scheduler", default=None, choices=("plateau", "steplr", "none"),
                        help="学习率调度器")
    parser.add_argument("--ckpt-every", type=int, default=None,
                        help="每 N 轮保存一次中间权重，0 表示不保存")
    parser.add_argument("--resume", default=None,
                        help="断点续训：'auto' 按模型名加载 <model>_latest.pt，或指定断点文件路径")
    parser.add_argument("--progress", default=None,
                        help="把实时进度写成 JSONL 文件（训练界面使用）")
    return parser.parse_args()


def to_raw(pred_scaled: np.ndarray, scaler, n_det: int) -> np.ndarray:
    flat = scaler.inverse_transform(pred_scaled.reshape(-1, n_det))
    return flat.reshape(pred_scaled.shape).astype(np.float32)


def build_day_series(test: dict, day, det: int, horizon: int):
    """挑选测试集里某一天、按 horizon 间隔取窗口，拼成一整天的连续序列。"""
    origin_t = pd.to_datetime(test["target_times"][:, 0])
    mask = origin_t.normalize() == pd.Timestamp(day)
    chosen, last = [], None
    for i in np.where(mask)[0]:
        if last is None or origin_t[i] - last >= pd.Timedelta(minutes=5 * horizon):
            chosen.append(i)
            last = origin_t[i]
    chosen = np.array(chosen)
    times = pd.to_datetime(test["target_times"][chosen].reshape(-1))
    y_true = test["y_raw"][chosen, :, det].reshape(-1)
    return times, y_true, chosen


def main() -> None:
    args = parse_args()
    bad = [m for m in args.models if m not in SUPPORTED_MODELS]
    if bad:
        raise ValueError(f"未知模型 {bad}，可选 {SUPPORTED_MODELS}")
    cfg = CONFIG
    if args.epochs:
        cfg.epochs = args.epochs
    if args.lr:
        cfg.lr = args.lr
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.optimizer:
        cfg.optimizer = args.optimizer
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.scheduler:
        cfg.scheduler = args.scheduler
    if args.ckpt_every is not None:
        cfg.ckpt_every = args.ckpt_every
    set_seed(cfg.seed)
    set_progress(args.progress)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 真实数据（硬门槛：缺失即报错停止，绝不生成合成数据）
    print("=" * 72)
    print("  TS-4 城市交通流量预测  |  真实数据实验")
    print("=" * 72)
    print(f"  设备        : {device}")
    print(f"  数据集      : {args.dataset}（选取 {args.n_detectors} 个连续检测器）")
    print(f"  模型        : {args.models}")
    print(f"  数据真实性  : 真实数据 ✓  is_real_data=true  synthetic=false")
    df, manifest = prepare_real_dataframe(args.dataset, args.n_detectors)
    print(f"  数据文件    : {manifest['raw_file']}")
    print(f"  SHA256      : {manifest['raw_file_sha256']}")
    print(f"  时间范围    : {manifest['time_start']} ~ {manifest['time_end']}"
          f"  ({manifest['sample_interval_min']} 分钟采样)")
    print(f"  单位        : {manifest['unit']}")
    print(f"  训练/验证/测试: {manifest['split_ranges']['train']['start'][:10]} ~ "
          f"{manifest['split_ranges']['test']['end'][:10]}")
    print(f"  manifest    : {MANIFEST_PATH}")
    print("=" * 72)

    emit(event="run_start", dataset=args.dataset, models=args.models,
         epochs=cfg.epochs, lr=cfg.lr, batch_size=cfg.batch_size,
         n_detectors=args.n_detectors,
         data={"file": manifest["raw_file"], "time_start": manifest["time_start"],
               "time_end": manifest["time_end"], "unit": manifest["unit"],
               "is_real_data": True, "synthetic": False,
               "sample_interval_min": manifest["sample_interval_min"]})

    data = build_dataset(df, cfg)
    info = describe_dataset(data, cfg)
    test = data["splits"]["test"]
    y_true = test["y_raw"]
    origins = test["origin"]
    times = test["target_times"]
    n_det = data["n_det"]
    print(f"  时间步 {info['n_timesteps']}，特征 {info['n_features']}，"
          f"样本数 {info['samples']}")

    # 2. 基线（原始单位）
    print("\n[2/4] 计算基线 ...")
    raw_series = data["raw_series"]
    baseline_preds = {
        "naive": naive_predictions(raw_series, origins, cfg.horizon),
        "seasonal_naive": naive_predictions(raw_series, origins, cfg.horizon, period=288),
    }
    all_preds = dict(baseline_preds)
    results = {name: compute_metrics(y_true, pred) for name, pred in baseline_preds.items()}
    for name, m in results.items():
        print(f"  {MODEL_LABELS[name]}: MAE={m['MAE']}, RMSE={m['RMSE']}, MAPE={m['MAPE(%)']}%")

    # 3. 深度模型
    print("\n[3/4] 训练模型 ...")

    # 数据增强：读取数据页保存的配置，仅作用于训练集
    aug_cfg = {}
    aug_path = OUT_DIR / "augment_config.json"
    if aug_path.exists():
        aug_cfg = json.loads(aug_path.read_text(encoding="utf-8"))
    aug_active = any(aug_cfg.get(k) for k in ("noise", "scale", "mask", "channel_drop"))
    tr_x = data["splits"]["train"]["x"]
    if aug_active:
        tr_x = augment_windows(tr_x, aug_cfg, seed=cfg.seed)
        print(f"  数据增强    : {aug_cfg}")
    else:
        print("  数据增强    : 未启用")

    train_loader = make_loader(tr_x, data["splits"]["train"]["y"],
                               cfg.batch_size, shuffle=True)
    val_loader = make_loader(data["splits"]["val"]["x"], data["splits"]["val"]["y"],
                             cfg.batch_size, shuffle=False)
    test_loader = make_loader(test["x"], test["y"], cfg.batch_size, shuffle=False)

    histories, params = {}, {}
    for name in args.models:
        print(f"\n--- {MODEL_LABELS.get(name, name)} ---")
        emit(event="model_start", model=name, label=MODEL_LABELS.get(name, name))
        model = build_model(name, data["n_features"], n_det, cfg).to(device)
        params[name] = count_parameters(model)
        print(f"  参数量: {params[name]:,}")
        emit(event="model_params", model=name, params=params[name])
        resume_path = None
        if args.resume:
            if args.resume == "auto":
                cand = CKPT_DIR / f"{name}_latest.pt"
                resume_path = cand if cand.exists() else None
            else:
                resume_path = Path(args.resume) if Path(args.resume).exists() else None
        model, history = train_model(
            model, train_loader, val_loader, cfg, device,
            on_epoch=lambda info, _n=name: emit(event="epoch", model=_n, **info),
            ckpt_path=(CKPT_DIR / f"{name}_latest.pt") if cfg.ckpt_every else None,
            resume_path=resume_path,
        )
        histories[name] = history
        torch.save(model.state_dict(), CKPT_DIR / f"{name}.pt")

        pred = to_raw(predict(model, test_loader, device), data["scaler"], n_det)
        all_preds[name] = pred
        results[name] = compute_metrics(y_true, pred)
        print(f"  测试集: MAE={results[name]['MAE']}, RMSE={results[name]['RMSE']}, "
              f"MAPE={results[name]['MAPE(%)']}%")
        emit(event="model_end", model=name,
             metrics={"MAE": results[name]["MAE"], "RMSE": results[name]["RMSE"],
                      "MAPE(%)": results[name]["MAPE(%)"]},
             best_val_mae=history.get("best_val_mae"),
             epochs_run=len(history["train_loss"]))

    # 4. 评估与作图
    print("\n[4/4] 生成报告产物 ...")
    details = {}
    for name, pred in all_preds.items():
        details[name] = {
            "MAE": results[name]["MAE"],
            "RMSE": results[name]["RMSE"],
            "MAPE(%)": results[name]["MAPE(%)"],
            "MAE_by_horizon": per_horizon_mae(y_true, pred),
            "MAE_by_detector": per_detector_mae(y_true, pred),
            "period": per_period_metrics(y_true, pred, times),
        }

    deep_models = [m for m in args.models if m in results]
    best_model = min(deep_models, key=lambda m: results[m]["MAE"]) if deep_models else "seasonal_naive"

    plot_model_comparison(results, FIG_DIR / "model_comparison.png")
    plot_error_by_horizon({k: details[k]["MAE_by_horizon"] for k in details},
                          5, FIG_DIR / "error_by_horizon.png")
    plot_per_detector(list(df.columns), details[best_model]["MAE_by_detector"], best_model,
                      FIG_DIR / "per_detector_mae.png")
    if histories:
        plot_loss_curves(histories, FIG_DIR / "loss_curves.png")

    # 预测曲线：测试集里样本最多的一天，检测器 1
    test_days = pd.to_datetime(times[:, 0]).normalize()
    day = test_days.value_counts().index[0]
    day_times, day_true, chosen = build_day_series(test, day, 0, cfg.horizon)
    day_preds = {
        name: pred[chosen, :, 0].reshape(-1)
        for name, pred in all_preds.items()
        if name in ("seasonal_naive", *deep_models)
    }
    plot_predictions(day_times, day_true, day_preds, df.columns[0], FIG_DIR / "predictions.png")

    summary = {
        "is_real_data": True,
        "synthetic": False,
        "dataset": info,
        "data_manifest": manifest,
        "data_manifest_path": str(MANIFEST_PATH),
        "config": cfg.__dict__,
        "params": params,
        "results": results,
        "details": details,
        "best_model": best_model,
        "prediction_day": str(pd.Timestamp(day).date()),
    }
    save_json(summary, OUT_DIR / "metrics.json")

    print("\n模型对比（测试集，单位：辆/5 分钟）")
    print(f"{'模型':<26}{'MAE':>10}{'RMSE':>10}{'MAPE(%)':>10}")
    for name, m in results.items():
        print(f"{MODEL_LABELS.get(name, name):<26}{m['MAE']:>10}{m['RMSE']:>10}{m['MAPE(%)']:>10}")
    print(f"\n最佳模型: {MODEL_LABELS.get(best_model, best_model)}")
    print(f"结果已写入 {OUT_DIR / 'metrics.json'}，图表在 {FIG_DIR}")

    figures = [
        str(FIG_DIR / "loss_curves.png"),
        str(FIG_DIR / "model_comparison.png"),
        str(FIG_DIR / "error_by_horizon.png"),
        str(FIG_DIR / "per_detector_mae.png"),
        str(FIG_DIR / "predictions.png"),
    ]
    emit(event="done", best_model=best_model,
         best_label=MODEL_LABELS.get(best_model, best_model),
         results={k: {"MAE": v["MAE"], "RMSE": v["RMSE"], "MAPE(%)": v["MAPE(%)"]}
                  for k, v in results.items()},
         metrics_path=str(OUT_DIR / "metrics.json"),
         figures=[f for f in figures if Path(f).exists()])
    if _PROGRESS is not None:
        _PROGRESS.close()


if __name__ == "__main__":
    main()
