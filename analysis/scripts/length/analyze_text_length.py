"""
数据集文本长度统计与分布可视化工具。

读取 JSONL 格式的数据集文件，统计每条新闻文本的字符长度，
按标签（REAL / FAKE）分组计算描述性统计量（均值、标准差、分位数等），
并绘制 SCI 论文风格的直方图 + KDE 分布图。

输出：
  - CSV 统计表格（含分组统计和总体统计）
  - 600 DPI 高分辨率 PNG 分布图（16:10 画布比例，SCI 配色）

用法：
    python analyze_text_length.py --in mcfend_test.jsonl
    python analyze_text_length.py --in mcfend_test.jsonl --out_csv stats.csv --out_img dist.png
"""

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

def load_jsonl(file_path: Path) -> pd.DataFrame:
    """读取 JSONL 文件（每行一个 JSON 对象），解析为 Pandas DataFrame。"""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return pd.DataFrame(data)

def configure_sci_style():
    """配置 SCI 论文风格：无衬线字体，中英文兼容，字号适当加大。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        # 中文字体排在前面，确保中文正常显示
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "PingFang SC",
                            "Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,

        # 字号全面增大
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.linewidth": 1.3,
        "xtick.major.width": 1.3,
        "ytick.major.width": 1.3,
        "figure.dpi": 100,
        "savefig.dpi": 600,
    })

def main():
    ap = argparse.ArgumentParser(description="统计文本长度，输出统计表格并绘制SCI风格分布图。")
    ap.add_argument("--in", dest="inp", required=True, help="输入的 JSONL 文件路径")
    ap.add_argument("--out_csv", default="./length_statistics.csv", help="输出的统计表格路径 (.csv)")
    ap.add_argument("--out_img", default="./length_distribution.png", help="输出的分布图片路径 (.png, .pdf)")
    args = ap.parse_args()

    inp_path = Path(args.inp)
    if not inp_path.exists():
        sys.exit(f"[ERROR] 找不到输入文件: {inp_path}")

    # 1. 加载数据并计算长度
    print("[Step 1/3] Loading data...")
    print("[LOAD] 加载数据中...")
    df = load_jsonl(inp_path)
    if "text" not in df.columns or "gold_label" not in df.columns:
        sys.exit("[ERROR] 数据格式不符，必须包含 'text' 和 'gold_label' 字段。")

    df["text_length"] = df["text"].apply(len)

    # 2. 统计信息并输出到表格
    print("[Step 2/3] Computing statistics...")
    print("[COMPUTE] 计算统计信息...")
    stats_by_label = df.groupby("gold_label")["text_length"].describe()
    stats_overall = df["text_length"].describe().to_frame().T
    stats_overall.index = ["ALL"]

    final_stats = pd.concat([stats_by_label, stats_overall])
    final_stats = final_stats.round(2)
    final_stats.to_csv(args.out_csv, encoding="utf-8-sig")
    print(f"[OK] 统计表格已保存至 {args.out_csv}")
    print(final_stats)

    # 3. 绘制 SCI 风格图表（中文显示，无衬线字体，加大字号，600 DPI）
    print("[Step 3/3] Drawing distribution plot...")
    print("[DRAW] 绘制分布图中...")
    configure_sci_style()

    # 映射英文标签为中文
    label_map = {"REAL": "真实", "FAKE": "虚假"}
    df["label_cn"] = df["gold_label"].map(label_map)

    # 设定 16:10 画布尺寸
    fig, ax = plt.subplots(figsize=(8, 5))   # 8/5 = 1.6

    # SCI 经典配色
    sci_palette = {"真实": "#2878B5", "虚假": "#C82423"}

    # 绘制直方图 + KDE 曲线
    sns.histplot(
        data=df,
        x="text_length",
        hue="label_cn",
        palette=sci_palette,
        bins=30,
        kde=True,
        alpha=0.6,
        edgecolor="black",
        linewidth=0.8,
        ax=ax
    )

    # ---------- 装饰 ----------
    ax.set_xlabel("文本长度 (字符数)", fontweight="bold")
    ax.set_ylabel("频数", fontweight="bold")

    # 去除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 浅灰色虚线网格 (仅 y 轴方向)
    ax.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
    ax.set_axisbelow(True)

    # 图例放在右上角，无边框
    legend = ax.legend(loc='upper right', frameon=False)
    for text in legend.get_texts():
        text.set_fontweight('bold')

    plt.tight_layout()
    plt.savefig(args.out_img, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"[OK] 高分辨率图片 (600 DPI) 已保存至 {args.out_img}")

if __name__ == "__main__":
    main()