"""实验结果高清论文级中文图表绘制脚本（300 DPI）。

读取 `results/tables/` 下的真实 CSV 实验数据，生成 4 张中文图表至 `results/figures/`：
1. `framework_arch.png`        —— 系统整体架构流程图
2. `hallucination_accuracy.png`—— 各方案幻觉率 vs 回答准确率对比柱状图
3. `retrieval_recall.png`      —— 检索召回率 Recall@K 与 MRR 对比图
4. `noise_robustness.png`      —— 不同噪声比例下的幻觉抑制鲁棒性曲线
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# 论文级学术配色（色盲友好）
PALETTE = {
    "native_llm": "#7F8C8D",
    "monolingual_rag": "#E67E22",
    "contrastive_rag_no_verify": "#2E86C1",
    "contrastive_rag_full": "#1E8449",
    "hallucination": "#C0392B",
    "accuracy": "#1F618D",
    "accent": "#6C3483",
}


def setup_chinese_font() -> str:
    """自动检测并配置系统可用的中文字体，避免乱码与负号方块。"""
    candidates: List[str] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "PingFang SC",
        "STHeiti",
        "SimSun",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = ""
    for name in candidates:
        if name in available:
            chosen = name
            break

    if not chosen:
        # 兜底：直接搜索字体文件路径中的常见中文字体
        for path_str in (
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ):
            p = Path(path_str)
            if p.exists():
                fm.fontManager.addfont(str(p))
                chosen = fm.FontProperties(fname=str(p)).get_name()
                break

    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FAFAFA"
    plt.rcParams["savefig.dpi"] = 300
    return chosen or "DejaVu Sans"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#1B2631",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.022",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#34495E",
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#2C3E50",
    label: str = "",
    rad: float = 0.0,
    style: str = "-|>",
    ls: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=14,
        linewidth=1.7,
        color=color,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(arrow)
    if label:
        mx = (start[0] + end[0]) / 2
        my = (start[1] + end[1]) / 2 + (0.032 if rad >= 0 else -0.022)
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#E5E8E8", linewidth=0.5, alpha=0.95),
            zorder=5,
        )


def plot_framework_architecture(out_path: Path) -> None:
    """绘制系统整体架构流程图（framework_arch.png）。"""
    fig, ax = plt.subplots(figsize=(13.5, 6.8), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # 标题
    ax.text(
        0.5,
        0.94,
        "面向低资源语言的对比式检索增强幻觉抑制系统架构",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#1B2631",
    )
    ax.text(
        0.5,
        0.895,
        "Dual-Lingual Contrastive Encoding · InfoNCE Reranking & Noise Filtering · Factual Consistency Verification Loop",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#566573",
    )

    # 顶部主流程区域背景
    panel = FancyBboxPatch(
        (0.025, 0.34),
        0.95,
        0.50,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        linewidth=1.1,
        edgecolor="#D5DBDB",
        facecolor="#F8FAFC",
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(panel)
    ax.text(0.042, 0.815, "在线推理与事实校验闭环", fontsize=9.2, color="#5D6D7E", fontweight="bold")

    # 第一行核心模块
    _draw_box(
        ax, 0.045, 0.56, 0.145, 0.19,
        "低资源 Query",
        "Swahili / Telugu\nBengali / Thai / VI",
        "#EBF5FB", "#2980B9",
    )
    _draw_box(
        ax, 0.23, 0.56, 0.165, 0.19,
        "双语对比编码器",
        "multilingual-e5-small\n+ 共享空间投影层",
        "#E8F8F5", "#16A085",
    )
    _draw_box(
        ax, 0.435, 0.56, 0.165, 0.19,
        "对比式重排过滤",
        "余弦精排 Top-K\n过滤低质噪声文档",
        "#FEF9E7", "#D68910",
    )
    _draw_box(
        ax, 0.64, 0.56, 0.145, 0.19,
        "大模型生成器",
        "DeepSeek / Qwen\n/ Gemini 统一接口",
        "#F5EEF8", "#7D3C98",
    )
    _draw_box(
        ax, 0.825, 0.56, 0.13, 0.19,
        "可信最终回答",
        "低幻觉 · 高准确\n可溯源证据支撑",
        "#EAFAF1", "#1E8449",
    )

    # 知识库输入
    _draw_box(
        ax, 0.23, 0.365, 0.165, 0.125,
        "含噪声多语言知识库",
        "TyDiQA / XQuAD 切片\n+ 可控比例噪声注入",
        "#FDEDEC", "#C0392B",
    )

    # 事实一致性校验分支
    _draw_box(
        ax, 0.54, 0.365, 0.245, 0.125,
        "事实一致性校验分支",
        "双语语义分 + 词法/数字蕴含核验\n低于阈值 → 结构化幻觉提示",
        "#EBF5FB", "#1F618D",
    )

    # 底部离线对比学习训练层
    train_panel = FancyBboxPatch(
        (0.025, 0.08),
        0.95,
        0.21,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        linewidth=1.1,
        edgecolor="#AED6F1",
        facecolor="#F4F9FD",
        zorder=1,
    )
    ax.add_patch(train_panel)
    ax.text(0.042, 0.26, "离线对比式优化目标（可微分训练层）", fontsize=9.2, color="#1F618D", fontweight="bold")

    _draw_box(
        ax, 0.06, 0.105, 0.26, 0.125,
        "正/负样本对构造",
        "正样本: Gold 相关证据文档\n负样本: 无关噪声 + 扰动硬负样本",
        "#FFFFFF", "#2980B9",
    )
    _draw_box(
        ax, 0.37, 0.105, 0.27, 0.125,
        "检索对比损失 (InfoNCE)",
        "拉近 (Query, Pos) 距离\n推远 (Query, Noise/Hard Neg)",
        "#FFFFFF", "#D68910",
    )
    _draw_box(
        ax, 0.69, 0.105, 0.26, 0.125,
        "事实一致对比损失",
        "InfoNCE + Margin Ranking\n对齐证据与忠实回答，排斥幻觉",
        "#FFFFFF", "#1E8449",
    )

    # 顶部水平主流程间距略微拉宽，确保箭头和标签清晰不遮挡
    _draw_arrow(ax, (0.19, 0.655), (0.23, 0.655))
    _draw_arrow(ax, (0.395, 0.655), (0.435, 0.655), label="")
    ax.text(
        0.415, 0.69, "候选池", ha="center", va="bottom", fontsize=7.6, color="#2C3E50", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92), zorder=5,
    )
    _draw_arrow(ax, (0.60, 0.655), (0.64, 0.655), label="")
    ax.text(
        0.62, 0.69, "可信证据", ha="center", va="bottom", fontsize=7.6, color="#2C3E50", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92), zorder=5,
    )
    _draw_arrow(ax, (0.785, 0.655), (0.825, 0.655), label="")
    ax.text(
        0.805, 0.69, "通过校验", ha="center", va="bottom", fontsize=7.6, color="#2C3E50", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92), zorder=5,
    )

    # 知识库 -> 编码器 & 重排
    _draw_arrow(ax, (0.312, 0.49), (0.312, 0.56), color="#C0392B")
    _draw_arrow(ax, (0.395, 0.43), (0.49, 0.56), color="#C0392B", rad=0.14)

    # 生成草稿 -> 校验分支 -> 修正回流
    _draw_arrow(ax, (0.725, 0.56), (0.725, 0.49), color="#7D3C98", label="")
    ax.text(
        0.742, 0.525, "草稿", ha="left", va="center", fontsize=8.0, color="#7D3C98", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#E5E8E8", linewidth=0.5, alpha=0.95), zorder=5,
    )
    _draw_arrow(ax, (0.665, 0.49), (0.665, 0.56), color="#1F618D", label="", ls="--")
    ax.text(
        0.648, 0.525, "幻觉提示修正", ha="right", va="center", fontsize=8.0, color="#1F618D", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#E5E8E8", linewidth=0.5, alpha=0.95), zorder=5,
    )
    _draw_arrow(ax, (0.785, 0.425), (0.89, 0.56), color="#1E8449", rad=0.22, label="达标放行")

    # 底部训练箭头
    _draw_arrow(ax, (0.32, 0.168), (0.37, 0.168), color="#2980B9")
    _draw_arrow(ax, (0.64, 0.168), (0.69, 0.168), color="#D68910")
    _draw_arrow(ax, (0.505, 0.23), (0.312, 0.365), color="#D68910", ls=":", label="更新投影层")
    _draw_arrow(ax, (0.82, 0.23), (0.68, 0.365), color="#1E8449", ls=":", label="校验边界约束")

    ax.text(
        0.5,
        0.025,
        "注：所有模块均支持轻量本地测试后端与 HuggingFace / OpenAI 兼容云端模型无缝切换。",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#7F8C8D",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_hallucination_vs_accuracy(summary_df: pd.DataFrame, out_path: Path) -> None:
    """绘制各方案 幻觉率 vs 回答准确率 对比分组柱状图。"""
    labels = summary_df["method_label"].tolist()
    hall = summary_df["hallucination_rate"].astype(float).to_numpy() * 100.0
    acc = summary_df["accuracy"].astype(float).to_numpy() * 100.0

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=300)
    bars_hall = ax.bar(
        x - width / 2,
        hall,
        width,
        label="幻觉率 ↓ (越低越好)",
        color=PALETTE["hallucination"],
        edgecolor="white",
        linewidth=0.8,
        alpha=0.92,
        zorder=3,
    )
    bars_acc = ax.bar(
        x + width / 2,
        acc,
        width,
        label="回答准确率 ↑ (越高越好)",
        color=PALETTE["accuracy"],
        edgecolor="white",
        linewidth=0.8,
        alpha=0.92,
        zorder=3,
    )

    for bar in bars_hall:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE["hallucination"],
        )
    for bar in bars_acc:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE["accuracy"],
        )

    noise_val = float(summary_df["noise_ratio"].iloc[0]) if "noise_ratio" in summary_df.columns else 0.4
    n_samples = int(summary_df["num_samples"].iloc[0]) if "num_samples" in summary_df.columns else 0
    ax.set_title(
        f"各方案幻觉率与回答准确率对比（噪声比例={noise_val:.0%}，样本数={n_samples}）",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
        color="#1B2631",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.0)
    ax.set_ylabel("百分比 (%)", fontsize=11.0)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#D5DBDB", fontsize=10.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_retrieval_recall(summary_df: pd.DataFrame, out_path: Path) -> None:
    """绘制检索召回率 Recall@1/3/5 与 MRR 对比图（仅保留具备检索模块的方案）。"""
    rag_df = summary_df[summary_df["method_id"] != "native_llm"].copy()
    if rag_df.empty:
        rag_df = summary_df.copy()

    metrics = [("recall@1", "Recall@1"), ("recall@3", "Recall@3"), ("recall@5", "Recall@5"), ("mrr", "MRR")]
    x = np.arange(len(metrics))
    n_methods = len(rag_df)
    width = 0.24 if n_methods >= 3 else 0.30

    fig, ax = plt.subplots(figsize=(10.2, 5.6), dpi=300)
    for i, (_, row) in enumerate(rag_df.iterrows()):
        mid = str(row["method_id"])
        label = str(row["method_label"])
        vals = [float(row[k]) * 100.0 for k, _ in metrics]
        offset = (i - (n_methods - 1) / 2.0) * width
        color = PALETTE.get(mid, "#2E86C1")
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            zorder=3,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=color,
            )

    ax.set_title(
        "检索性能对比：Recall@1 / Recall@3 / Recall@5 与 MRR",
        fontsize=13.5,
        fontweight="bold",
        pad=32,
        color="#1B2631",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10.8, fontweight="bold")
    ax.set_ylabel("得分 (%)", fontsize=11.0)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=max(1, n_methods),
        frameon=True,
        facecolor="white",
        edgecolor="#D5DBDB",
        fontsize=9.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_noise_robustness(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """绘制不同噪声比例下的幻觉抑制鲁棒性曲线。"""
    markers = {
        "native_llm": "o",
        "monolingual_rag": "s",
        "contrastive_rag_no_verify": "^",
        "contrastive_rag_full": "D",
    }
    linestyles = {
        "native_llm": ":",
        "monolingual_rag": "--",
        "contrastive_rag_no_verify": "-.",
        "contrastive_rag_full": "-",
    }

    marker_sizes = {
        "native_llm": 6.5,
        "monolingual_rag": 7.0,
        "contrastive_rag_no_verify": 9.2,
        "contrastive_rag_full": 6.6,
    }
    zorders = {
        "native_llm": 2,
        "monolingual_rag": 3,
        "contrastive_rag_no_verify": 4,
        "contrastive_rag_full": 5,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=300)

    for method_id in ("native_llm", "monolingual_rag", "contrastive_rag_no_verify", "contrastive_rag_full"):
        sub = sweep_df[sweep_df["method_id"] == method_id].sort_values("noise_ratio")
        if sub.empty:
            continue
        x_vals = sub["noise_ratio"].astype(float).to_numpy() * 100.0
        hall_vals = sub["hallucination_rate"].astype(float).to_numpy() * 100.0
        acc_vals = sub["accuracy"].astype(float).to_numpy() * 100.0
        label = str(sub["method_label"].iloc[0])
        color = PALETTE.get(method_id, "#34495E")

        ax1.plot(
            x_vals,
            hall_vals,
            marker=markers.get(method_id, "o"),
            linestyle=linestyles.get(method_id, "-"),
            linewidth=2.2,
            markersize=marker_sizes.get(method_id, 7.0),
            color=color,
            label=label,
            zorder=zorders.get(method_id, 3),
        )
        ax2.plot(
            x_vals,
            acc_vals,
            marker=markers.get(method_id, "o"),
            linestyle=linestyles.get(method_id, "-"),
            linewidth=2.2,
            markersize=marker_sizes.get(method_id, 7.0),
            color=color,
            label=label,
            zorder=zorders.get(method_id, 3),
        )

        # 仅在 60% 高噪声端标注单语基线与完整方案的关键对比值，避免拥挤
        if method_id in ("monolingual_rag", "contrastive_rag_full") and len(x_vals) > 0:
            dy_h = 5.0 if method_id == "monolingual_rag" else -7.5
            dy_a = -7.5 if method_id == "monolingual_rag" else 5.0
            ax1.text(
                x_vals[-1],
                hall_vals[-1] + dy_h,
                f"{hall_vals[-1]:.1f}%",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=color,
                zorder=6,
            )
            ax2.text(
                x_vals[-1],
                acc_vals[-1] + dy_a,
                f"{acc_vals[-1]:.1f}%",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=color,
                zorder=6,
            )

    for ax, title, ylabel in (
        (ax1, "幻觉率随噪声比例变化曲线（越低越鲁棒）", "幻觉率 (%)"),
        (ax2, "回答准确率随噪声比例变化曲线（越高越稳定）", "回答准确率 (%)"),
    ):
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=11, color="#1B2631")
        ax.set_xlabel("知识库噪声文档比例 (%)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_ylim(-4, 110)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    xticks = sorted(sweep_df["noise_ratio"].astype(float).unique() * 100.0)
    ax1.set_xticks(xticks)
    ax2.set_xticks(xticks)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#D5DBDB",
        fontsize=9.5,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def generate_all_plots(tables_dir: Path, figures_dir: Path) -> None:
    font_name = setup_chinese_font()
    print(f"[Plot] 已启用中文字体: {font_name}")

    summary_path = tables_dir / "summary_metrics.csv"
    sweep_path = tables_dir / "noise_robustness.csv"

    arch_out = figures_dir / "framework_arch.png"
    plot_framework_architecture(arch_out)
    print(f"[Plot] 已生成: {arch_out}")

    if not summary_path.exists():
        raise FileNotFoundError(
            f"未找到实验汇总表 {summary_path}。请先运行 `python scripts/run_experiment.py --smoke_test`。"
        )
    summary_df = pd.read_csv(summary_path, encoding="utf-8-sig")

    ha_out = figures_dir / "hallucination_accuracy.png"
    plot_hallucination_vs_accuracy(summary_df, ha_out)
    print(f"[Plot] 已生成: {ha_out}")

    recall_out = figures_dir / "retrieval_recall.png"
    plot_retrieval_recall(summary_df, recall_out)
    print(f"[Plot] 已生成: {recall_out}")

    if sweep_path.exists():
        sweep_df = pd.read_csv(sweep_path, encoding="utf-8-sig")
        noise_out = figures_dir / "noise_robustness.png"
        plot_noise_robustness(sweep_df, noise_out)
        print(f"[Plot] 已生成: {noise_out}")
    else:
        print(f"[Plot] 提示：未找到 {sweep_path}，已跳过 noise_robustness.png 绘制。")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成课程实验高清中文论文级图表 (300 DPI)")
    parser.add_argument("--tables_dir", type=Path, default=PROJECT_ROOT / "results" / "tables", help="指标 CSV 目录")
    parser.add_argument("--figures_dir", type=Path, default=PROJECT_ROOT / "results" / "figures", help="输出图表目录")
    args = parser.parse_args()
    generate_all_plots(tables_dir=args.tables_dir, figures_dir=args.figures_dir)


if __name__ == "__main__":
    main()
