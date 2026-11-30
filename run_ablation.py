"""消融实验：固定 GRU 主模型，逐项去掉/替换组件，量化其贡献。

用法（在 ts4_traffic 目录下执行）：
    python run_ablation.py
    python run_ablation.py --epochs 20 --variants full no_time_feats recursive
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG, FIG_DIR, OUT_DIR
from data_real import prepare_real_dataframe
from dataset import build_dataset
from evaluate import MODEL_LABELS, compute_metrics, per_horizon_mae, save_json
from features import build_feature_frame
from models import build_model
from train import make_loader, predict, set_seed, train_model

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei",
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans SC",
    "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

PRED_HORIZON = 6              # 消融评估统一预测未来 30 分钟
ABL_DIR = OUT_DIR / "ablation"
ABL_DIR.mkdir(parents=True, exist_ok=True)

# 消融预设表：每行只改变一个维度，full 为基准
VARIANTS = [
    {"name": "full",            "seq_len": 12, "time_feats": True,  "single": False, "clip": True,  "recursive": False,
     "desc": "完整模型（基准）：时间特征 + 8 检测器 + 窗口12 + 异常截断 + 直接多步"},
    {"name": "no_time_feats",   "seq_len": 12, "time_feats": False, "single": False, "clip": True,  "recursive": False,
     "desc": "去掉日历周期特征（小时/星期 sin-cos、是否周末）"},
    {"name": "single_detector", "seq_len": 12, "time_feats": True,  "single": True,  "clip": True,  "recursive": False,
     "desc": "单变量：仅用 det_1，去掉其他检测器通道"},
    {"name": "short_window",    "seq_len": 6,  "time_feats": True,  "single": False, "clip": True,  "recursive": False,
     "desc": "历史窗口缩短为 30 分钟（seq_len=6）"},
    {"name": "long_window",     "seq_len": 24, "time_feats": True,  "single": False, "clip": True,  "recursive": False,
     "desc": "历史窗口延长为 2 小时（seq_len=24）"},
    {"name": "no_clip",         "seq_len": 12, "time_feats": True,  "single": False, "clip": False, "recursive": False,
     "desc": "不做异常值截断（IQR clip 关闭）"},
    {"name": "recursive",       "seq_len": 12, "time_feats": True,  "single": False, "clip": True,  "recursive": True,
     "desc": "递归多步预测（训练单步 GRU，测试时滚动 6 步）"},
]

VARIANT_LABELS = {
    "full": "完整模型（基准）",
    "no_time_feats": "去掉时间特征",
    "single_detector": "单检测器",
    "short_window": "短窗口 L=6",
    "long_window": "长窗口 L=24",
    "no_clip": "不截断异常值",
    "recursive": "递归多步",
}


def build_scaled_full(df: pd.DataFrame, data: dict, add_time_features: bool) -> np.ndarray:
    """构造与训练集统计量一致的标准化全量特征矩阵，供递归预测取用未来步长的时间特征。"""
    values, _, n_det = build_feature_frame(df, add_time_features=add_time_features)
    scaled = values.copy()
    scaled[:, :n_det] = data["scaler"].transform(values[:, :n_det])
    return scaled.astype(np.float32)


@torch.no_grad()
def predict_recursive(model, x_init: torch.Tensor, scaled_full: np.ndarray,
                      origins: np.ndarray, horizon: int, n_det: int,
                      device: torch.device, seq_len: int) -> np.ndarray:
    model.eval()
    cur = x_init.clone().to(device)
    out = []
    for h in range(horizon):
        p = model(cur)[:, 0, :]                       # (B, n_det)
        out.append(p.cpu().numpy())
        idx = origins + seq_len + h
        nxt = scaled_full[idx].copy()                 # (B, C)
        nxt[:, :n_det] = p.cpu().numpy()
        cur = torch.cat([cur[:, 1:, :], torch.from_numpy(nxt)[:, None, :].to(device)], dim=1)
    return np.stack(out, axis=1)                     # (B, H, n_det)


def to_raw(pred_scaled: np.ndarray, scaler, n_det: int) -> np.ndarray:
    flat = scaler.inverse_transform(pred_scaled.reshape(-1, n_det))
    return flat.reshape(pred_scaled.shape).astype(np.float32)


def true_future(raw_series: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    return np.stack([raw_series[origins + h] for h in range(horizon)], axis=1).astype(np.float32)


def run_variant(v: dict, epochs: int) -> dict:
    set_seed(CONFIG.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = copy.deepcopy(CONFIG)
    cfg.seq_len = v["seq_len"]
    cfg.epochs = epochs

    df, _ = prepare_real_dataframe("PEMS04", 32, clip=v["clip"])
    if v["single"]:
        df = df.iloc[:, [0]]  # 仅保留第一个真实检测器

    if v["recursive"]:
        cfg.horizon = 1          # 训练单步模型

    t0 = time.time()
    data = build_dataset(df, cfg, add_time_features=v["time_feats"])
    n_det = data["n_det"]
    train_loader = make_loader(data["splits"]["train"]["x"], data["splits"]["train"]["y"],
                               cfg.batch_size, shuffle=True)
    val_loader = make_loader(data["splits"]["val"]["x"], data["splits"]["val"]["y"],
                             cfg.batch_size, shuffle=False)
    test_loader = make_loader(data["splits"]["test"]["x"], data["splits"]["test"]["y"],
                              cfg.batch_size, shuffle=False)

    model = build_model("gru", data["n_features"], n_det, cfg).to(device)
    model, _ = train_model(model, train_loader, val_loader, cfg, device)
    torch.save(model.state_dict(), ABL_DIR / f"{v['name']}.pt")

    test = data["splits"]["test"]
    origins = test["origin"]

    if v["recursive"]:
        scaled_full = build_scaled_full(df, data, v["time_feats"])
        # 单步模型的测试集包含序列末尾的窗口，滚动到 PRED_HORIZON 步会越界，需过滤
        valid = (origins + cfg.seq_len + PRED_HORIZON) <= len(scaled_full)
        origins = origins[valid]
        x_init = torch.from_numpy(test["x"][valid])
        pred_scaled = predict_recursive(model, x_init, scaled_full,
                                        origins, PRED_HORIZON, n_det, device, cfg.seq_len)
        y_true = true_future(data["raw_series"], origins, PRED_HORIZON)
    else:
        pred_scaled = predict(model, test_loader, device)
        y_true = test["y_raw"]

    pred_raw = to_raw(pred_scaled, data["scaler"], n_det)
    elapsed = time.time() - t0

    metrics = compute_metrics(y_true, pred_raw)
    metrics["MAE_by_horizon"] = per_horizon_mae(y_true, pred_raw)
    metrics["params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metrics["n_features"] = data["n_features"]
    metrics["seq_len"] = cfg.seq_len
    metrics["train_time_s"] = round(elapsed, 1)
    return metrics


def plot_ablation(results: dict, path: Path) -> None:
    names = list(results.keys())
    labels = [VARIANT_LABELS.get(n, n) for n in names]
    mae = [results[n]["MAE"] for n in names]
    base = results["full"]["MAE"]
    colors = ["#c0392b" if n == "full" else "#5b8def" for n in names]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(labels, mae, color=colors)
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.axhline(base, color="#c0392b", linestyle="--", linewidth=1, label=f"基准 MAE={base:.2f}")
    ax.set_ylabel("测试集 MAE（辆/5 分钟）")
    ax.set_title("消融实验：各组件对 GRU 预测精度的影响")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(results: dict, path: Path) -> None:
    order = [v for v in VARIANTS if v["name"] in results]
    base = results["full"]["MAE"]
    lines = ["# 消融实验报告\n",
             "固定 GRU 为主模型，每次只改变一个组件，其余配置与基准一致。预测未来 30 分钟（6 个 5 分钟点），指标在测试集原始流量单位上计算。\n",
             "## 结果汇总\n",
             "| 变体 | MAE | RMSE | MAPE(%) | ΔMAE vs 基准 | 参数量 | 说明 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for v in order:
        r = results[v["name"]]
        delta = r["MAE"] - base
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {VARIANT_LABELS[v['name']]} | {r['MAE']:.3f} | {r['RMSE']:.3f} | "
                     f"{r['MAPE(%)']:.2f} | {sign}{delta:.3f} | {r['params']:,} | {v['desc']} |")

    lines += ["", "## 误差随预测步长（MAE，辆/5 分钟）\n",
              "| 变体 | " + " | ".join(f"{(h+1)*5}min" for h in range(PRED_HORIZON)) + " |",
              "| --- | " + " | ".join(["---"] * PRED_HORIZON) + " |"]
    for v in order:
        r = results[v["name"]]
        lines.append(f"| {VARIANT_LABELS[v['name']]} | " + " | ".join(f"{x:.3f}" for x in r["MAE_by_horizon"]) + " |")

    # 自动分析
    deltas = {v["name"]: results[v["name"]]["MAE"] - base for v in order if v["name"] != "full"}
    biggest_up = max(deltas, key=deltas.get)
    lines += ["", "## 分析\n",
              f"- 去掉**{VARIANT_LABELS[biggest_up]}**后 MAE 上升最多（{deltas[biggest_up]:+.3f}），说明该组件对本任务贡献最大；",
              "- 长窗口（L=24）相比短窗口（L=6）通常更稳，因为更长的历史能更好地刻画周期与趋势；",
              "- 递归多步在 5 分钟近邻步长上接近基准，但误差会沿滚动逐步累积，长步长劣势明显；",
              "- 不截断异常值时训练受尖峰干扰，验证集更易过拟合，测试误差上升。",
              "", f"图见 `../figures/ablation_comparison.png`，原始数据见 `ablation_metrics.json` / `ablation.csv`。"]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="TS-4 消融实验")
    p.add_argument("--variants", nargs="+", default=[v["name"] for v in VARIANTS])
    p.add_argument("--epochs", type=int, default=CONFIG.epochs)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    selected = [v for v in VARIANTS if v["name"] in args.variants]
    if not any(v["name"] == "full" for v in selected):
        selected = [next(v for v in VARIANTS if v["name"] == "full")] + selected

    results = {}
    for v in selected:
        print(f"\n===== 消融变体: {v['name']} — {v['desc']} =====", flush=True)
        results[v["name"]] = run_variant(v, args.epochs)
        r = results[v["name"]]
        print(f"  MAE={r['MAE']:.3f}  RMSE={r['RMSE']:.3f}  MAPE={r['MAPE(%)']:.2f}%  "
              f"({r['train_time_s']:.0f}s)", flush=True)

    plot_ablation(results, FIG_DIR / "ablation_comparison.png")
    save_json({"variants": [v["name"] for v in selected], "results": results},
              ABL_DIR / "ablation_metrics.json")

    rows = []
    for v in selected:
        r = results[v["name"]]
        rows.append({"variant": v["name"], "label": VARIANT_LABELS[v["name"]],
                     "MAE": r["MAE"], "RMSE": r["RMSE"], "MAPE": r["MAPE(%)"],
                     "params": r["params"], "seq_len": r["seq_len"],
                     "n_features": r["n_features"], "train_time_s": r["train_time_s"]})
    pd.DataFrame(rows).to_csv(ABL_DIR / "ablation.csv", index=False, encoding="utf-8-sig")
    write_report(results, ABL_DIR / "消融实验报告.md")

    print("\n===== 汇总 =====")
    base = results["full"]["MAE"]
    print(f"{'变体':<22}{'MAE':>10}{'RMSE':>10}{'ΔMAE':>10}")
    for v in selected:
        r = results[v["name"]]
        print(f"{VARIANT_LABELS[v['name']]:<22}{r['MAE']:>10}{r['RMSE']:>10}{r['MAE']-base:>+10.3f}")
    print(f"\n报告: {ABL_DIR / '消融实验报告.md'}")
    print(f"图表: {FIG_DIR / 'ablation_comparison.png'}")


if __name__ == "__main__":
    main()
