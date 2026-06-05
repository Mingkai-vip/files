"""
CHEF 数据集文本长度综合可视化工具。

生成多种图表用于全面分析数据集的文本长度分布特征：
  1. 直方图（原始数据，含 5%/95% 截断阈值线）
  2. 截断后直方图（移除前后 5% 极端值后的分布）
  3. 箱线图（原始 vs 截断数据对比，展示离群点）
  4. 小提琴图（原始 vs 截断数据密度分布对比）
  5. 累积分布函数图（ECDF，证明截断阈值的合理性）
  6. 2×2 综合面板图（上述图表的组合展示）

所有图表采用 SCI 论文风格（无衬线字体、中英文兼容、600 DPI、16:10 比例）。

用法：
    python plot_chef_length_comparison.py --in chef_data.json
    python plot_chef_length_comparison.py --in chef_data.json --out_path ./figures --out_prefix chef
"""

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# 标签映射：CHEF 原始定义 0 为 真实，1 为 虚假
# ---------------------------------------------------------------------------
# CHEF 原始标签映射：0 → 真实, 1 → 虚假
LABEL_MAP = {
    0: "真实",
    1: "虚假"
}

# SCI 经典配色
SCI_PALETTE = {"真实": "#2878B5", "虚假": "#C82423"}

def load_chef_json_to_df(file_path: Path) -> pd.DataFrame:
    """读取原始 CHEF JSON 文件，提取 claim/title 作为文本，计算长度，返回 DataFrame。"""
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    records = []
    for item in raw_data:
        raw_label = item.get("label")
        if raw_label not in LABEL_MAP:
            continue

        claim = (item.get("claim") or "").strip()
        title = (item.get("title") or "").strip()
        text = claim if claim else title

        if not text:
            continue

        records.append({
            "文本内容": text,
            "标签": LABEL_MAP[raw_label],
            "文本长度": len(text)
        })

    return pd.DataFrame(records)

def configure_sci_style():
    """配置 SCI 论文风格图表参数，强制使用无衬线字体 (Sans-serif) 兼容中英文"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        # 中文字体排在前面，确保中文正常显示
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "PingFang SC",
                            "Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,

        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,

        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
    })

def despine_ax(ax):
    """去除顶部和右侧的边框线（SCI 风格），并添加浅灰色虚线网格。"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
    ax.set_axisbelow(True)   # 网格置于数据层之下

# ==========================================
# 绘图子模块
# ==========================================

def plot_histogram(ax, df_raw, q05, q95):
    """绘制直方图 (展示原始分布与截断阈值)"""
    sns.histplot(
        data=df_raw, x="文本长度", hue="标签", palette=SCI_PALETTE,
        bins=50, kde=True, alpha=0.6, edgecolor="black", linewidth=0.8, ax=ax
    )
    ax.axvline(x=q05, color='#555555', linestyle='--', linewidth=1.5, label=f"5% 截断线 ({q05:.0f})")
    ax.axvline(x=q95, color='#555555', linestyle='--', linewidth=1.5, label=f"95% 截断线 ({q95:.0f})")

    ax.set_title("直方图 (原始数据分布)", fontweight="bold")
    ax.set_xlabel("文本长度 (字符数)")
    ax.set_ylabel("频数")
    # 因为有 axvline 提供了 label，这里使用 legend 不会报错
    ax.legend(loc='upper right')
    despine_ax(ax)

def plot_trimmed_histogram(ax, df_trimmed):
    """绘制直方图 (截断后数据：移除前后 5%)"""
    sns.histplot(
        data=df_trimmed, x="文本长度", hue="标签", palette=SCI_PALETTE,
        bins=30, kde=True, alpha=0.6, edgecolor="black", linewidth=0.8, ax=ax
    )
    ax.set_title("直方图 (截断数据 5%-95%)", fontweight="bold")
    ax.set_xlabel("文本长度 (字符数)")
    ax.set_ylabel("频数")
    # seaborn 的 histplot 会自动生成图例，无需手动调 ax.legend()
    sns.move_legend(ax, "upper right")
    despine_ax(ax)

def plot_boxplot(ax, df_combined):
    """绘制箱线图 (对比预处理前后离群点)"""
    sns.boxplot(
        data=df_combined, x="数据集", y="文本长度", hue="标签",
        palette=SCI_PALETTE, ax=ax, width=0.6, linewidth=1.2, fliersize=3
    )
    ax.set_title("箱线图 (原始数据 vs 截断数据)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("文本长度 (字符数)")
    # 已删除手动 legend() 以消除警告
    despine_ax(ax)

def plot_violinplot(ax, df_combined):
    """绘制小提琴图 (对比预处理前后数据密度分布)"""
    sns.violinplot(
        data=df_combined, x="数据集", y="文本长度", hue="标签",
        split=True, inner="quartile", palette=SCI_PALETTE, ax=ax, linewidth=1.2
    )
    ax.set_title("小提琴图 (原始 vs 截断)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("文本长度 (字符数)")
    # 已删除手动 legend() 以消除警告
    despine_ax(ax)

def plot_ecdf(ax, df_raw, q05, q95):
    """绘制累积分布函数图 (证明 5% 与 95% 截断的合理性)"""
    sns.ecdfplot(
        data=df_raw, x="文本长度", hue="标签",
        palette=SCI_PALETTE, linewidth=2, ax=ax
    )
    ax.axhline(0.95, color='gray', linestyle='--', linewidth=1.2)
    ax.axhline(0.05, color='gray', linestyle='--', linewidth=1.2)
    ax.axvline(q95, color='gray', linestyle=':', linewidth=1.2)
    ax.axvline(q05, color='gray', linestyle=':', linewidth=1.2)

    ax.set_title("累积分布图 (原始数据)", fontweight="bold")
    ax.set_xlabel("文本长度 (字符数)")
    ax.set_ylabel("累积概率")
    # 不加这一行 seaborn 默认也会画，但这里有辅助线需要图例
    despine_ax(ax)

# ==========================================
# 主程序
# ==========================================

def main():
    ap = argparse.ArgumentParser(description="绘制长度分布的综合多子图与单图")
    ap.add_argument("--in", dest="inp", required=True, help="输入的原始 CHEF JSON 文件路径")
    ap.add_argument("--out_prefix", default="chef_length", help="输出文件的前缀名")
    ap.add_argument("--out_path", default=".", help="输出文件的保存目录 (默认为当前目录)")
    args = ap.parse_args()

    inp_path = Path(args.inp)
    out_dir = Path(args.out_path)
    prefix = args.out_prefix

    if not inp_path.exists():
        sys.exit(f"[ERROR] 找不到输入文件: {inp_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DIR] 输出目录设置为: {out_dir.resolve()}")

    # 1. 加载与处理数据
    print("[Step 1/3] Loading and preparing data...")
    print("[LOAD] 正在加载并准备数据...")
    df_raw = load_chef_json_to_df(inp_path)

    if df_raw.empty:
        sys.exit("[ERROR] 没有找到有效的数据，请检查 JSON 文件格式。")

    q05 = df_raw["文本长度"].quantile(0.05)
    q95 = df_raw["文本长度"].quantile(0.95)

    df_trimmed = df_raw[(df_raw["文本长度"] >= q05) & (df_raw["文本长度"] <= q95)].copy()

    df_raw["数据集"] = "原始数据"
    df_trimmed["数据集"] = "截断数据 (5%-95%)"
    df_combined = pd.concat([df_raw, df_trimmed])

    # 2. 统计信息导出 CSV
    stats = df_combined.groupby(["数据集", "标签"])["文本长度"].describe()
    overall_stats = df_combined.groupby(["数据集"])["文本长度"].describe()
    overall_stats.index = pd.MultiIndex.from_product([overall_stats.index, ["全部汇总"]])
    final_stats = pd.concat([stats, overall_stats]).sort_index().round(2)

    csv_path = out_dir / f"{prefix}_统计表格.csv"
    final_stats.to_csv(csv_path, encoding="utf-8-sig")
    print(f"[OK] 统计数据已保存至 {csv_path}")

    # 3. 准备绘图
    print("[Step 2/3] Generating charts...")
    configure_sci_style()
    print("[DRAW] 正在生成图表...")

    # ----- 单张图 (统一 16:10 比例) -----
    # 原始直方图
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_histogram(ax, df_raw, q05, q95)
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_直方图.png", dpi=600, bbox_inches="tight", facecolor='white')
    plt.close()

    # 新增：截断后直方图
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_trimmed_histogram(ax, df_trimmed)
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_截断后直方图.png", dpi=600, bbox_inches="tight", facecolor='white')
    plt.close()

    # 箱线图
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_boxplot(ax, df_combined)
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_箱线图.png", dpi=600, bbox_inches="tight", facecolor='white')
    plt.close()

    # 小提琴图
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_violinplot(ax, df_combined)
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_小提琴图.png", dpi=600, bbox_inches="tight", facecolor='white')
    plt.close()

    # 累积分布图
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_ecdf(ax, df_raw, q05, q95)
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_累积分布图.png", dpi=600, bbox_inches="tight", facecolor='white')
    plt.close()

    print("   [OK] 单张图表已成功保存。")

    # ----- 2x2 面板图 (16:10 比例) -----
    # 面板图维持四种不一样的图做组合：原始直方图、箱线图、小提琴图、累积分布图
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    plot_histogram(axes[0, 0], df_raw, q05, q95)
    plot_boxplot(axes[0, 1], df_combined)
    plot_violinplot(axes[1, 0], df_combined)
    plot_ecdf(axes[1, 1], df_raw, q05, q95)

    plt.tight_layout(pad=4.0)
    panel_path = out_dir / f"{prefix}_2x2_综合面板图.png"
    plt.savefig(panel_path, dpi=600, bbox_inches="tight", facecolor='white')
    plt.close()

    print(f"   [OK] 2x2 综合面板图已保存至 {panel_path}")
    print("[Step 3/3] All tasks completed.")
    print("[DONE] 所有任务已完成！")

if __name__ == "__main__":
    main()