"""模型推理：加载训练好的权重，在测试集上预测并输出指标与预测结果。

仅使用真实数据；真实文件缺失会报错停止。

用法（在 ts4_traffic 目录下执行）：
    python inference.py --model gru
    python inference.py --model informer --dataset PEMS04 --save outputs/preds.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from config import CONFIG, CKPT_DIR, OUT_DIR, SUPPORTED_MODELS
from data_real import prepare_real_dataframe
from dataset import build_dataset
from evaluate import compute_metrics, per_horizon_mae
from models import build_model
from train import make_loader, predict, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="流量预测模型推理（真实数据）")
    p.add_argument("--model", default="gru", help=f"可选: {', '.join(SUPPORTED_MODELS)}")
    p.add_argument("--dataset", default="PEMS04", choices=("PEMS04", "PEMS08"))
    p.add_argument("--n-detectors", type=int, default=32)
    p.add_argument("--ckpt", default=None, help="权重路径，默认 outputs/checkpoints/<model>.pt")
    p.add_argument("--save", default=None, help="把预测结果保存到该 CSV")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型 {args.model}，可选 {SUPPORTED_MODELS}")
    set_seed(CONFIG.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device} | 数据集: {args.dataset} | 模型: {args.model} | 真实数据 ✓")

    df, manifest = prepare_real_dataframe(args.dataset, args.n_detectors)
    print(f"  数据: {manifest['raw_file']}  时间: {manifest['time_start']} ~ {manifest['time_end']}")
    data = build_dataset(df, CONFIG)
    te = data["splits"]["test"]
    test_loader = make_loader(te["x"], te["y"], CONFIG.batch_size, shuffle=False)

    model = build_model(args.model, data["n_features"], data["n_det"], CONFIG).to(device)
    ckpt = args.ckpt or str(CKPT_DIR / f"{args.model}.pt")
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"已加载权重: {ckpt}")

    n_det = data["n_det"]
    pred_scaled = predict(model, test_loader, device)
    pred = data["scaler"].inverse_transform(pred_scaled.reshape(-1, n_det)).reshape(pred_scaled.shape)
    pred = pred.astype(np.float32)

    m = compute_metrics(te["y_raw"], pred)
    print(f"\n测试集指标（原始单位）:")
    print(f"  MAE = {m['MAE']:.3f}")
    print(f"  RMSE = {m['RMSE']:.3f}")
    print(f"  MAPE = {m['MAPE(%)']:.2f}%")
    print("\n分步长 MAE:")
    for step, mae in enumerate(per_horizon_mae(te["y_raw"], pred), start=1):
        print(f"  步长 {step}（+{step * 5} 分钟）: {mae:.3f}")

    if args.save:
        cols = list(df.columns)
        flat_pred = pred.reshape(-1, n_det)
        times = te["target_times"].reshape(-1)
        out = pd.DataFrame(flat_pred, columns=cols)
        out.insert(0, "timestamp", times)
        out.to_csv(args.save, index=False, encoding="utf-8-sig")
        print(f"\n预测结果已保存: {args.save}")


if __name__ == "__main__":
    main()
