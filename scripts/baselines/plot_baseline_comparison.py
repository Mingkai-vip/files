"""
基线方法核心指标对比柱状图。

绘制三种基线方法（Zero-Shot / Chain-of-Thought / Self-Reflect）的
Accuracy 和 Macro-F1 对比柱状图，采用 SCI 论文风格：
  - 16:10 画布比例
  - 经典 SCI 配色（蓝 #2878B5 / 红 #C82423）
  - 600 DPI 高分辨率输出
  - 最优方法（SR）用黑色虚线框突出标注

用法（从项目根目录运行）：
    python scripts/baselines/plot_baseline_comparison.py

输出：
    results/baselines/baseline_core_metrics.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from pathlib import Path

# 输出目录：相对于项目根目录的 results/baselines/
OUT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "baselines"

# ==================== 数据准备 ====================
# 三种基线方法的核心指标（手动填入，来自各 baseline_*_metrics.json）
methods = ['ZS', 'CoT', 'SR']       # Zero-Shot, Chain-of-Thought, Self-Reflect
accuracy = [82.47, 85.06, 87.01]    # 各方法的准确率 (%)
f1_macro = [82.47, 85.06, 87.01]   # 各方法的宏平均 F1 (%)

x = np.arange(len(methods))
width = 0.35
# 改用 SCI 经典对比色：蓝 #2878B5，红 #C82423
colors = ['#2878B5', '#C82423']

# ==================== 学术风格设置（严格遵循 SCI 规则）====================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "PingFang SC",
                        "Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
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

fig, ax = plt.subplots(figsize=(10, 6.25))  # 16:10

# 绘制分组柱状图：左侧蓝色为 Accuracy，右侧红色为 Macro-F1
bars1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)',
               color=colors[0], edgecolor='black', linewidth=0.8, alpha=0.9)
bars2 = ax.bar(x + width/2, f1_macro, width, label='F1-macro (%)',
               color=colors[1], edgecolor='black', linewidth=0.8, alpha=0.9)

# 数值标签（加粗字体）
for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(methods, fontweight='bold')
ax.set_ylabel('分数 (%)', fontweight='bold')
ax.set_ylim(0, 95)
ax.set_yticks(np.arange(0, 96, 10))

# 浅灰色虚线网格（仅 y 轴）
ax.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
ax.set_axisbelow(True)

# 隐藏顶部和右侧边框，左、下边框线宽已由全局 axes.linewidth 控制
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 图例置于右上角，无边框，文字加粗
legend = ax.legend(frameon=False, loc='upper right')
for text in legend.get_texts():
    text.set_fontweight('bold')

# 黑色虚线框突出最优方法（SR，索引2）
idx = 2  # SR 是三种基线中表现最好的方法
left = x[idx] - width/2 - 0.2
right = x[idx] + width/2 + 0.2
top = max(accuracy[idx], f1_macro[idx]) + 2
bottom = 0
rect = patches.Rectangle((left, bottom), right - left, top - bottom,
                         linewidth=2.5, edgecolor='black', linestyle='--',
                         facecolor='none', zorder=5)
ax.add_patch(rect)

plt.tight_layout()
print("[Step 1/2] Generating chart...")
OUT_DIR.mkdir(parents=True, exist_ok=True)
out_path = OUT_DIR / "baseline_core_metrics.png"
plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
print(f"[Step 2/2] [OK] 图表已保存至 {out_path}")
plt.show()