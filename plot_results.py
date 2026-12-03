import os
import argparse
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = "figures"


def setup_matplotlib(lang: str = "zh") -> None:
    """設定高解析度與跨平台字型，避免 Windows 中文亂碼"""
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.unicode_minus"] = False

    if lang == "zh":
        plt.rcParams["font.sans-serif"] = [
            "Microsoft JhengHei",
            "PingFang TC",
            "Noto Sans CJK TC",
            "SimHei",
            "DejaVu Sans",
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def plot_confusion_matrix(lang: str = "zh") -> str:
    """圖 1：Hold-out (80/20) 混淆矩陣熱力圖"""
    # shape: (2, 2) -> 列=真實標籤 [Reject, Accept], 欄=預測標籤 [Reject, Accept]
    cm = np.array([[1658, 164], [261, 352]], dtype=np.int64)
    assert cm.shape == (2, 2) and cm.sum() == 2435, "混淆矩陣總樣本數應為 2435"

    # 依列計算召回率百分比 -> shape: (2, 2)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if lang == "zh":
        labels = ["退稿 (Reject)", "錄取 (Accept)"]
        ax.set_title("SVM 快篩分類器混淆矩陣 (Hold-out 80/20, N=2,435)", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("模型預測標籤 (Predicted Label)", fontsize=11, labelpad=8)
        ax.set_ylabel("真實標籤 (Ground Truth)", fontsize=11, labelpad=8)
        cbar.set_label("論文篇數", fontsize=10)
    else:
        labels = ["Reject (0)", "Accept (1)"]
        ax.set_title("SVM Screening Confusion Matrix (Hold-out 80/20, N=2,435)", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
        ax.set_ylabel("True Label", fontsize=11, labelpad=8)
        cbar.set_label("Paper Count", fontsize=10)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#1A237E"
            text = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"01_confusion_matrix_{lang}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_ablation(lang: str = "zh") -> str:
    """圖 2：特徵通道消融對比圖 (5-d vs 768-d vs 773-d, 5-Fold CV)"""
    if lang == "zh":
        configs = ["純人工統計特徵\n(5 維)", "純 SciBERT 語意\n(768 維)", "雙通道混合特徵\n(773 維，本系統)"]
        metrics = ["Accuracy (%)", "Macro-F1 (%)", "ROC-AUC (×100)"]
        title = "實驗 1：特徵通道消融對比 (5-Fold CV Mean ± Std)"
        ylabel = "效能分數 (%)"
    else:
        configs = ["Statistical Only\n(5-d)", "SciBERT Only\n(768-d)", "Hybrid Full\n(773-d, Ours)"]
        metrics = ["Accuracy (%)", "Macro-F1 (%)", "ROC-AUC (×100)"]
        title = "Exp 1: Feature Channel Ablation (5-Fold CV Mean ± Std)"
        ylabel = "Score (%)"

    # shape: (3_metrics, 3_configs)
    means = np.array([
        [74.87, 82.99, 83.17],  # Accuracy
        [45.34, 75.99, 76.29],  # Macro-F1
        [63.38, 88.54, 88.79],  # ROC-AUC * 100
    ], dtype=np.float32)

    stds = np.array([
        [0.15, 0.28, 0.31],
        [1.00, 0.51, 0.51],
        [0.23, 0.30, 0.32],
    ], dtype=np.float32)

    x = np.arange(len(configs))
    width = 0.25
    colors = ["#1565C0", "#EF6C00", "#5E35B1"]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for i in range(len(metrics)):
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset,
            means[i],
            width,
            yerr=stds[i],
            capsize=4,
            label=metrics[i],
            color=colors[i],
            alpha=0.92,
            edgecolor="white",
        )
        for bar, val in zip(bars, means[i]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#212121",
            )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=10.5)
    ax.set_ylim(35, 98)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, loc="upper left", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"02_feature_ablation_{lang}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scaling_ablation(lang: str = "zh") -> str:
    """圖 3：StandardScaler 尺度標準化消融對比圖 (突顯 Macro-F1 暴跌 33.49%)"""
    if lang == "zh":
        metrics = ["Accuracy (%)", "Macro-F1 (%)", "ROC-AUC (×100)"]
        lbl_wo = "移除 StandardScaler (原始尺度直接拼接)"
        lbl_w = "啟用 StandardScaler (尺度對齊，本系統)"
        title = "實驗 2：特徵尺度標準化消融 (773 維混合特徵, 5-Fold CV)"
        ylabel = "效能分數 (%)"
        callout = "未標準化導致 Macro-F1\n重挫 -33.49%！"
    else:
        metrics = ["Accuracy (%)", "Macro-F1 (%)", "ROC-AUC (×100)"]
        lbl_wo = "w/o StandardScaler (Raw Concatenation)"
        lbl_w = "w/ StandardScaler (Scale Aligned, Ours)"
        title = "Exp 2: Feature Scaling Ablation (773-d Hybrid, 5-Fold CV)"
        ylabel = "Score (%)"
        callout = "Macro-F1 collapses\nby -33.49% w/o Scaling!"

    # shape: (3,)
    wo_means = np.array([74.84, 42.80, 68.21], dtype=np.float32)
    wo_stds = np.array([0.02, 0.01, 4.94], dtype=np.float32)
    w_means = np.array([83.17, 76.29, 88.79], dtype=np.float32)
    w_stds = np.array([0.31, 0.51, 0.32], dtype=np.float32)

    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    bars_wo = ax.bar(
        x - width / 2, wo_means, width, yerr=wo_stds, capsize=4,
        label=lbl_wo, color="#B0BEC5", edgecolor="#546E7A", linewidth=1.2
    )
    bars_w = ax.bar(
        x + width / 2, w_means, width, yerr=w_stds, capsize=4,
        label=lbl_w, color="#1565C0", edgecolor="#0D47A1", linewidth=1.2
    )

    for bars, vals, stds in [(bars_wo, wo_means, wo_stds), (bars_w, w_means, w_stds)]:
        for bar, val, std in zip(bars, vals, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + std + 1.2,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#212121",
            )

    # 標註 Macro-F1 劇烈落差
    ax.annotate(
        callout,
        xy=(1 - width / 2, 46.0),
        xytext=(0.55, 62.0),
        arrowprops=dict(arrowstyle="->", color="#C62828", lw=2.0),
        fontsize=10,
        fontweight="bold",
        color="#C62828",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFEBEE", edgecolor="#C62828", lw=1.2),
        ha="center",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(30, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, loc="upper left", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"03_scaling_ablation_{lang}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cascade_gate_tradeoff(lang: str = "zh") -> str:
    """圖 4：級聯雙閘門閾值權衡曲線 (LLM 節省率 vs. 免 LLM 直判準確率)"""
    if lang == "zh":
        gates = ["嚴格閘門\n(10%–90%)", "預設閘門 (推薦)\n(20%–80%)", "積極省成本\n(30%–70%)"]
        title = "實驗 3：級聯雙閘門閾值權衡分析 (5-Fold Out-of-Fold)"
        y1_lbl = "LLM 呼叫節省率 / 攔截比例 (%)"
        y2_lbl = "免 LLM 直接判定準確率 (%)"
        bar_lbl = "LLM 呼叫節省率 (Skip Rate)"
        line_lbl = "免 LLM 直判準確率 (Direct Accuracy)"
        badge = "最佳平衡點\n節省 69.54% / 準確 92.76%"
    else:
        gates = ["Strict Gate\n(10%–90%)", "Default Gate (Ours)\n(20%–80%)", "Aggressive Gate\n(30%–70%)"]
        title = "Exp 3: Cascade Dual-Gate Trade-off (5-Fold Out-of-Fold)"
        y1_lbl = "LLM Call Skip Rate (%)"
        y2_lbl = "Direct Decision Accuracy (%)"
        bar_lbl = "LLM Call Skip Rate (%)"
        line_lbl = "Direct Decision Accuracy (%)"
        badge = "Optimal Trade-off\n69.54% Saved / 92.76% Acc"

    # shape: (3,)
    skip_rates = np.array([50.75, 69.54, 81.56], dtype=np.float32)
    direct_accs = np.array([96.68, 92.76, 88.83], dtype=np.float32)
    x = np.arange(len(gates))

    fig, ax1 = plt.subplots(figsize=(8.2, 5.2))

    # 左軸：長條圖（LLM 節省率）
    bar_colors = ["#90CAF9", "#1565C0", "#90CAF9"]
    bars = ax1.bar(x, skip_rates, width=0.45, color=bar_colors, alpha=0.88, edgecolor="#0D47A1", label=bar_lbl)
    ax1.set_ylabel(y1_lbl, fontsize=11, color="#0D47A1", fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.tick_params(axis="y", labelcolor="#0D47A1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(gates, fontsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, skip_rates):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val - 6.5,
            f"{val:.2f}%",
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="white" if val > 60 else "#0D47A1",
        )

    # 右軸：折線圖（免 LLM 直判準確率）
    ax2 = ax1.twinx()
    line = ax2.plot(
        x, direct_accs, color="#E65100", marker="o", markersize=9, linewidth=2.8, label=line_lbl
    )
    ax2.set_ylabel(y2_lbl, fontsize=11, color="#E65100", fontweight="bold")
    ax2.set_ylim(82, 101)
    ax2.tick_params(axis="y", labelcolor="#E65100")

    for xi, acc in zip(x, direct_accs):
        ax2.text(
            xi,
            acc + 0.8,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#BF360C",
        )

    # 突顯預設閘門 20%-80%
    ax2.annotate(
        badge,
        xy=(1, 92.76),
        xytext=(1.42, 97.5),
        arrowprops=dict(arrowstyle="->", color="#4527A0", lw=1.8),
        fontsize=9.5,
        fontweight="bold",
        color="#311B92",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EDE7F6", edgecolor="#4527A0", lw=1.2),
        ha="center",
    )

    ax1.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # 合併雙軸圖例
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="lower left", frameon=True, fontsize=9.5)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"04_cascade_gate_tradeoff_{lang}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoPeer 實驗數據視覺化繪圖腳本")
    parser.add_argument(
        "--lang",
        choices=["zh", "en"],
        default="zh",
        help="圖表語言：zh (繁體中文，預設) 或 en (英文論文版)",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    setup_matplotlib(lang=args.lang)

    generated: List[str] = [
        plot_confusion_matrix(lang=args.lang),
        plot_feature_ablation(lang=args.lang),
        plot_scaling_ablation(lang=args.lang),
        plot_cascade_gate_tradeoff(lang=args.lang),
    ]

    print(f"🎉 已成功輸出 {len(generated)} 張高解析度 (300 DPI) 圖表至 {OUTPUT_DIR}/：")
    for path in generated:
        print(f"   • {path}")


if __name__ == "__main__":
    main()