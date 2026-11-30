"""飞桨（PaddlePaddle）版一键实验：基线 + LSTM / GRU / Transformer / TCN / Informer。

数据与 PyTorch 版完全相同（真实 PeMS PEMS04，经 data_real 清洗与 dataset 滑窗），
产物写入 outputs_paddle/，不覆盖 PyTorch 版的 outputs/，便于两框架对照。

用法（在 ts4_traffic 目录下执行）：
    python run_experiments_paddle.py
    python run_experiments_paddle.py --models lstm gru --epochs 20
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import paddle
import pandas as pd

from config import CONFIG, OUT_DIR, ROOT, SUPPORTED_MODELS
from data_real import prepare_real_dataframe, MANIFEST_PATH
from dataset import build_dataset, describe_dataset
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
from models_paddle import build_model, count_parameters
from train_paddle import predict, set_seed, train_model

PADDLE_OUT = ROOT / "outputs_paddle"
PADDLE_CKPT = PADDLE_OUT / "checkpoints"
PADDLE_FIG = PADDLE_OUT / "figures"
for _d in (PADDLE_OUT, PADDLE_CKPT, PADDLE_FIG):
    _d.mkdir(parents=True, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="TS-4 交通流量预测（飞桨 PaddlePaddle，真实数据）")
    p.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS))
    p.add_argument("--dataset", default="PEMS04", choices=("PEMS04", "PEMS08"))
    p.add_argument("--n-detectors", type=int, default=32)
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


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
    set_seed(cfg.seed)
    paddle.set_device("cpu")

    print("=" * 72)
    print("  TS-4 城市交通流量预测  |  飞桨 PaddlePaddle 真实数据实验")
    print("=" * 72)
    print(f"  框架        : PaddlePaddle {paddle.__version__} (CPU)")
    print(f"  数据集      : {args.dataset}（选取 {args.n_detectors} 个连续检测器）")
    print(f"  模型        : {args.models}")
    print("  数据真实性  : 真实数据 ✓  is_real_data=true  synthetic=false")
    df, manifest = prepare_real_dataframe(args.dataset, args.n_detectors)
    print(f"  数据文件    : {manifest['raw_file']}")
    print(f"  SHA256      : {manifest['raw_file_sha256']}")
    print(f"  时间范围    : {manifest['time_start']} ~ {manifest['time_end']}"
          f"  ({manifest['sample_interval_min']} 分钟采样)")
    print(f"  单位        : {manifest['unit']}")
    print(f"  manifest    : {MANIFEST_PATH}")
    print("=" * 72)

    data = build_dataset(df, cfg)
    info = describe_dataset(data, cfg)
    test = data["splits"]["test"]
    y_true = test["y_raw"]
    origins = test["origin"]
    times = test["target_times"]
    n_det = data["n_det"]
    print(f"  时间步 {info['n_timesteps']}，特征 {info['n_features']}，样本数 {info['samples']}")

    # 基线
    print("\n[1/3] 计算基线 ...")
    raw_series = data["raw_series"]
    all_preds = {
        "naive": naive_predictions(raw_series, origins, cfg.horizon),
        "seasonal_naive": naive_predictions(raw_series, origins, cfg.horizon, period=288),
    }
    results = {name: compute_metrics(y_true, pred) for name, pred in all_preds.items()}
    for name, m in results.items():
        print(f"  {MODEL_LABELS[name]}: MAE={m['MAE']}, RMSE={m['RMSE']}, MAPE={m['MAPE(%)']}%")

    # 深度模型
    print("\n[2/3] 训练飞桨模型 ...")
    tr, va = data["splits"]["train"], data["splits"]["val"]
    histories, params = {}, {}
    for name in args.models:
        print(f"\n--- {MODEL_LABELS.get(name, name)}（Paddle）---")
        model = build_model(name, data["n_features"], n_det, cfg)
        params[name] = count_parameters(model)
        print(f"  参数量: {params[name]:,}")
        t0 = time.time()
        model, history = train_model(model, tr["x"], tr["y"], va["x"], va["y"], cfg)
        histories[name] = history
        paddle.save(model.state_dict(), str(PADDLE_CKPT / f"{name}.pdparams"))
        print(f"  用时 {time.time() - t0:.0f}s，权重已保存: {PADDLE_CKPT / (name + '.pdparams')}")

        pred = to_raw(predict(model, test["x"], cfg.batch_size), data["scaler"], n_det)
        all_preds[name] = pred
        results[name] = compute_metrics(y_true, pred)
        print(f"  测试集: MAE={results[name]['MAE']}, RMSE={results[name]['RMSE']}, "
              f"MAPE={results[name]['MAPE(%)']}%")

    # 报告产物
    print("\n[3/3] 生成报告产物 ...")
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

    plot_model_comparison(results, PADDLE_FIG / "model_comparison.png")
    plot_error_by_horizon({k: details[k]["MAE_by_horizon"] for k in details}, 5,
                          PADDLE_FIG / "error_by_horizon.png")
    plot_per_detector(list(df.columns), details[best_model]["MAE_by_detector"], best_model,
                      PADDLE_FIG / "per_detector_mae.png")
    if histories:
        plot_loss_curves(histories, PADDLE_FIG / "loss_curves.png")

    test_days = pd.to_datetime(times[:, 0]).normalize()
    day = test_days.value_counts().index[0]
    day_times, day_true, chosen = build_day_series(test, day, 0, cfg.horizon)
    day_preds = {
        name: pred[chosen, :, 0].reshape(-1)
        for name, pred in all_preds.items()
        if name in ("seasonal_naive", *deep_models)
    }
    plot_predictions(day_times, day_true, day_preds, df.columns[0], PADDLE_FIG / "predictions.png")

    summary = {
        "framework": f"PaddlePaddle {paddle.__version__}",
        "device": "cpu",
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
    out_json = PADDLE_OUT / "metrics_paddle.json"
    save_json(summary, out_json)

    print("\n飞桨模型对比（测试集，单位：辆/5 分钟）")
    print(f"{'模型':<26}{'MAE':>10}{'RMSE':>10}{'MAPE(%)':>10}")
    for name, m in results.items():
        print(f"{MODEL_LABELS.get(name, name):<26}{m['MAE']:>10}{m['RMSE']:>10}{m['MAPE(%)']:>10}")
    print(f"\n最佳模型: {MODEL_LABELS.get(best_model, best_model)}")
    print(f"结果已写入 {out_json}，图表在 {PADDLE_FIG}")

    # 与 PyTorch 版对照（若存在）
    torch_json = OUT_DIR / "metrics.json"
    if torch_json.exists():
        tj = json.loads(torch_json.read_text(encoding="utf-8"))
        print("\nPyTorch vs Paddle 对照（MAE）")
        print(f"{'模型':<16}{'PyTorch':>12}{'Paddle':>12}{'差异':>12}")
        for name in args.models:
            if name in tj.get("results", {}):
                a = tj["results"][name]["MAE"]
                b = results[name]["MAE"]
                print(f"{MODEL_LABELS.get(name, name):<16}{a:>12.3f}{b:>12.3f}{b - a:>+12.3f}")


if __name__ == "__main__":
    main()
