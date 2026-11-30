"""飞桨版推理：加载训练好的 .pdparams 权重，在真实测试集上评估。

用法（在 ts4_traffic 目录下执行）：
    python inference_paddle.py --model gru
    python inference_paddle.py --model transformer --save outputs_paddle/preds.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import paddle
import pandas as pd

from config import CONFIG, SUPPORTED_MODELS
from data_real import prepare_real_dataframe
from dataset import build_dataset
from evaluate import compute_metrics, per_horizon_mae
from models_paddle import build_model
from train_paddle import predict, set_seed
from run_experiments_paddle import PADDLE_CKPT


def parse_args():
    p = argparse.ArgumentParser(description="流量预测模型推理（飞桨，真实数据）")
    p.add_argument("--model", default="gru", help=f"可选: {', '.join(SUPPORTED_MODELS)}")
    p.add_argument("--dataset", default="PEMS04", choices=("PEMS04", "PEMS08"))
    p.add_argument("--n-detectors", type=int, default=32)
    p.add_argument("--ckpt", default=None, help="权重路径，默认 outputs_paddle/checkpoints/<model>.pdparams")
    p.add_argument("--save", default=None, help="把预测结果保存到该 CSV")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型 {args.model}，可选 {SUPPORTED_MODELS}")
    set_seed(CONFIG.seed)
    paddle.set_device("cpu")

    print(f"框架: PaddlePaddle {paddle.__version__} (CPU) | 数据集: {args.dataset} | "
          f"模型: {args.model} | 真实数据 ✓")

    df, manifest = prepare_real_dataframe(args.dataset, args.n_detectors)
    print(f"  数据: {manifest['raw_file']}  时间: {manifest['time_start']} ~ {manifest['time_end']}")
    data = build_dataset(df, CONFIG)
    te = data["splits"]["test"]

    model = build_model(args.model, data["n_features"], data["n_det"], CONFIG)
    ckpt = args.ckpt or str(PADDLE_CKPT / f"{args.model}.pdparams")
    model.set_state_dict(paddle.load(ckpt))
    model.eval()
    print(f"已加载权重: {ckpt}")

    n_det = data["n_det"]
    pred_scaled = predict(model, te["x"], CONFIG.batch_size)
    pred = data["scaler"].inverse_transform(pred_scaled.reshape(-1, n_det)).reshape(pred_scaled.shape)
    pred = pred.astype(np.float32)

    m = compute_metrics(te["y_raw"], pred)
    print("\n测试集指标（原始单位）:")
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
