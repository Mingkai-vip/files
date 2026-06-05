"""
原始 CHEF 数据集文本长度统计与分布可视化工具。

读取 CHEF 原始 JSON 文件（非 JSONL），提取 claim / title 字段作为文本，
统计字符长度并按标签（0=REAL, 1=FAKE）分组计算描述性统计量，
同时绘制 SCI 论文风格的直方图 + KDE 分布图。

与 analyze_text_length.py 的区别：
  - 输入格式：原始 CHEF JSON（数组格式）而非 JSONL
  - 标签编码：整数 0/1 而非字符串 REAL/FAKE
  - 适用于尚未经过预处理的原始数据探索

用法：
    python analyze_chef_raw_length.py --in chef_data.json
    python analyze_chef_raw_length.py --in chef_data.json --out_csv stats.csv --out_img dist.png
"""

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# 标签映射：CHEF 原始定义 0 为 REAL，1 为 FAKE
# ---------------------------------------------------------------------------
LABEL_MAP = {
    0: "REAL",
    1: "FAKE"
}

# 中文显示映射
CN_LABEL_MAP = {"REAL": "真实", "FAKE": "虚假"}


def load_chef_json_to_df(file_path: Path) -> pd.DataFrame:
    """读取原始 CHEF JSON 文件（数组格式），提取 claim/title 作为文本，
    将整数标签 (0=REAL, 1=FAKE) 映射为字符串，并计算文本长度。"""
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
            "text": text,
            "gold_label": LABEL_MAP[raw_label],
            "text_length": len(text)
        })

    return pd.DataFrame(records)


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
    ap = argparse.ArgumentParser(description="统计原始 CHEF JSON 的文本长度，输出表格并绘制SCI风格图。")
    ap.add_argument("--in", dest="inp", required=True, help="输入的原始 CHEF JSON 文件路径")
    ap.add_argument("--out_csv", default="raw_length_statistics.csv", help="输出的统计表格路径 (.csv)")
    ap.add_argument("--out_img", default="raw_length_distribution.png", help="输出的分布图片路径 (.png)")
    args = ap.parse_args()

    inp_path = Path(args.inp)
    if not inp_path.exists():
        sys.exit(f"[ERROR] 找不到输入文件: {inp_path}")

    # 1. 加载数据并计算长度
    print("[Step 1/3] Loading data...")
    print(f"[LOAD] 正在加载原始 JSON 数据: {inp_path}...")
    try:
        df = load_chef_json_to_df(inp_path)
        print(f"   成功加载 {len(df)} 条有效记录。")
    except Exception as e:
        sys.exit(f"[ERROR] JSON 解析失败: {e}")

    if df.empty:
        sys.exit("[ERROR] 没有找到有效的数据，请检查 JSON 文件格式。")

    # 2. 统计信息并输出到表格
    print("[Step 2/3] Computing statistics...")
    print("[COMPUTE] 计算统计信息...")
    stats_by_label = df.groupby("gold_label")["text_length"].describe()
    stats_overall = df["text_length"].describe().to_frame().T
    stats_overall.index = ["ALL"]

    final_stats = pd.concat([stats_by_label, stats_overall]).round(2)
    final_stats.to_csv(args.out_csv, encoding="utf-8-sig")
    print(f"[OK] 统计表格已保存至 {args.out_csv}")
    print("-" * 50)
    print(final_stats)
    print("-" * 50)

    # 3. 绘制 SCI 风格图表（中文显示，无衬线字体，加大字号）
    print("[Step 3/3] Drawing distribution plot...")
    print("[DRAW] 绘制分布图中...")
    configure_sci_style()

    # 映射英文标签为中文
    df["label_cn"] = df["gold_label"].map(CN_LABEL_MAP)

    # 16:10 画布尺寸
    fig, ax = plt.subplots(figsize=(8, 5))   # 8/5 = 1.6

    # SCI 经典配色（中文键）
    sci_palette = {"真实": "#2878B5", "虚假": "#C82423"}

    sns.histplot(
        data=df,
        x="text_length",
        hue="label_cn",               # 使用中文标签
        palette=sci_palette,
        bins=50,                      # 原始数据集较大，保留 50 bins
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