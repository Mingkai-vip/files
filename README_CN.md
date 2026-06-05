# RADAR：基于自适应检索增强的多智能体辩论框架

**Retrieval-Augmented Debate with Adaptive Reasoning**

Version 2.0 (Evidence-Based)

[English Version](README.md)

---

## 📌 项目简介

RADAR 是一个**面向虚假新闻检测的多智能体辩论框架**，将错误信息检测问题重新建模为结构化的现实世界辩论。系统的设计理念源于"真理越辩越明"。

### 核心设计

系统协调多个基于 LLM 的智能体进行结构化辩论：

- **正方智能体（Affirmative）** — 论证新闻声明为真
- **反方智能体（Negative）** — 论证新闻声明为假
- **法官智能体（Judge）** — 从五个维度（事实准确性、来源可靠性、推理一致性、语言清晰度、伦理责任）评估双方论点，并给出最终判决

### 核心特性

| 特性 | 说明 |
|---|---|
| **多智能体辩论** | 四阶段结构化辩论：开场陈述 → 质询反驳 → 自由辩论 → 总结陈词 |
| **证据检索** | 双来源证据：Wikipedia（静态百科知识）+ Tavily（实时网络搜索） |
| **自适应检索** | 自由辩论阶段动态重写搜索查询（借鉴 Tool-MAD 框架） |
| **领域感知画像** | 自动检测新闻领域，为辩手生成领域相关的专业背景 |
| **多维度评分** | 五位独立法官从不同维度分别打分 |
| **辩论完整性规则** | 反幻觉约束机制，防止辩手编造虚假引用 |

### 系统架构

```
                    ┌─────────────────────────────────────┐
                    │         debate_config.py             │
                    │   （提示词、参数、API 密钥）            │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │         debate_engine.py             │
                    │   Debate.run():                      │
                    │   1. 领域检测与角色画像生成              │
                    │   2. 证据收集与注入                    │
                    │   3. 多阶段辩论执行                    │
                    │   4. 评分与裁决                       │
                    └──┬──────────┬───────────┬───────────┘
                       │          │           │
            ┌──────────▼──┐ ┌────▼────┐ ┌────▼──────────┐
            │ llm_agent.py│ │evidence │ │debate_metrics │
            │  (Agent ×N) │ │_system  │ │  （评分模块）   │
            └──────┬──────┘ └────┬────┘ └───────────────┘
                   │             │
            ┌──────▼──────┐ ┌───▼────────────────────┐
            │token_utils  │ │ Wikipedia API + Tavily  │
            │（Token 计数） │ │ （双来源检索）            │
            └─────────────┘ └────────────────────────┘
```

> **注意**：当前代码包含简化的提示词用于演示。如需获得更全面的实验结果，建议使用更强的模型并配合更详细、更结构化的提示词。

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：`openai`、`backoff`、`tiktoken`、`requests`、`tavily-python`（可选，用于实时搜索）。

### 2. 配置 API 密钥

编辑 `src/radar/debate_config.py` 设置 API 凭据：

```python
# DeepSeek 配置
DEEPSEEK_API_KEY: str = "your-deepseek-api-key"
DEEPSEEK_API_BASE: str = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL: str = "deepseek-chat"

# Tavily 配置（可选，用于实时网络搜索）
ENABLE_TAVILY: bool = True
TAVILY_API_KEY: str = "your-tavily-api-key"
```

### 3. 准备数据

将 JSONL 格式的数据集放入 `data/` 目录，每行包含：

```json
{
  "id": "news_001",
  "text": "待验证的新闻声明内容...",
  "gold_label": "FAKE",
  "raw_label": "谣言",
  "platform": "weibo",
  "publish_time": "2023/2/2"
}
```

### 4. 运行实验

**单样本冒烟测试**（验证完整流程）：
```bash
python scripts/run_radar_sample.py
```

**批量运行 RADAR**：
```bash
python scripts/run_radar_batch.py --in data/mcfend_test.jsonl --limit 10    # 快速测试
python scripts/run_radar_batch.py --in data/mcfend_test.jsonl               # 完整运行
python scripts/run_radar_batch.py --in data/mcfend_test.jsonl --lang en     # 英文检索
```

**运行基线方法**：
```bash
python scripts/baselines/run_zero_shot.py --in data/mcfend_test.jsonl
python scripts/baselines/run_chain_of_thought.py --in data/mcfend_test.jsonl
python scripts/baselines/run_self_reflect.py --in data/mcfend_test.jsonl
```

**分析与对比结果**：
```bash
# 单方法分析
python scripts/analyze_debate_results.py --in results/RADAR/RADAR

# 多方法对比
python scripts/analyze_debate_results.py --compare \
    RADAR=results/RADAR/RADAR \
    ZS=results/baselines/ZS \
    CoT=results/baselines/CoT \
    SR=results/baselines/SR
```

### 5. 查看结果

所有结果保存在 `results/` 目录下：

```
results/
├── RADAR/                          # RADAR 批量运行输出
│   ├── RADAR/                      #   每条样本的详细结果 JSON
│   ├── radar_index.jsonl           #   汇总索引（每行一条样本摘要）
│   ├── radar_metrics.json          #   整体评估指标（Accuracy、F1 等）
│   └── errors.log                  #   失败样本详情
├── baselines/                      # 基线方法输出
│   ├── ZS/ CoT/ SR/               #   每条样本的详细结果 JSON
│   └── baseline_*_metrics.json     #   各方法的整体指标
└── report.md                       # 由 analyze_debate_results.py 生成
```

---

## 📂 项目结构

```
RADAR/
├── src/radar/                      # 核心源码（Python 包）
│   ├── __init__.py
│   ├── debate_config.py            #   配置（API 密钥、提示词模板、参数）
│   ├── debate_engine.py            #   多智能体辩论引擎（Debate 类）
│   ├── llm_agent.py                #   LLM 智能体封装（重试、记忆压缩）
│   ├── evidence_system.py          #   证据检索系统（Wikipedia + Tavily）
│   ├── debate_metrics.py           #   指标计算与输出工具
│   └── token_utils.py              #   Token 计数与上下文窗口工具
│
├── scripts/                        # 执行脚本（入口点）
│   ├── run_radar_batch.py          #   RADAR 批量运行
│   ├── run_radar_sample.py         #   单样本端到端冒烟测试
│   ├── analyze_debate_results.py   #   结果分析与方法对比
│   ├── test_tavily_api.py          #   Tavily API 连通性测试
│   └── baselines/                  #   基线方法运行脚本
│       ├── run_zero_shot.py        #     零样本基线
│       ├── run_chain_of_thought.py #     思维链基线
│       ├── run_self_reflect.py     #     自我反思基线
│       └── plot_baseline_comparison.py  # 基线对比可视化
│
├── analysis/                       # 数据分析与可视化
│   ├── scripts/
│   │   ├── length/                 #   文本长度统计脚本
│   │   └── compare/                #   长度分布对比脚本
│   └── output/                     #   生成的图表和表格
│       ├── length/                 #   长度分布图和 CSV
│       └── compare/                #   综合对比图和 CSV
│
├── data/                           # 数据集文件（不纳入版本控制）
├── results/                        # 实验结果（不纳入版本控制）
├── docs/                           # 文档
├── .gitignore
├── README.md                       # 英文文档
├── README_CN.md                    # 中文文档（本文件）
└── requirements.txt
```

---

## 📊 输出格式

### 单样本结果 JSON

```json
{
  "id": "news_001",
  "news_text": "苹果公司将于明年发布新型量子计算机。",
  "gold_label": "FAKE",
  "platform": "technology",
  "domain": "technology",
  "profiles": {
    "Affirmative_Opening": "...",
    "Negative_Opening": "..."
  },
  "evidence_data": {
    "keywords": ["Apple", "quantum computer"],
    "evidence": {
      "wiki::Apple": {
        "title": "Apple Inc.",
        "extract": "...",
        "stance": "NEUTRAL",
        "source": "wikipedia"
      }
    }
  },
  "adaptive_retrieval": {
    "enabled": true,
    "log": [
      {"speaker": "Affirmative_Free", "action": "rewrite_hit", "query": "...", "n_hits": 2}
    ]
  },
  "scores": {"Affirmative": 12, "Negative": 15},
  "verdict": "FAKE",
  "summary": "...",
  "transcript": [
    {"speaker": "Affirmative_Opening", "text": "..."},
    {"speaker": "Negative_Opening", "text": "..."}
  ]
}
```

### 整体指标 JSON

```json
{
  "method": "RADAR",
  "full_name": "Retrieval-Augmented Debate with Adaptive Reasoning",
  "execution_summary": {
    "total_processed": 200,
    "total_correct": 174,
    "total_skipped_cached": 0,
    "total_errors": 0,
    "time_elapsed_minutes": 45.2
  },
  "metrics": {
    "accuracy": 0.87,
    "precision_fake": 0.89,
    "recall_fake": 0.85,
    "f1_fake": 0.87,
    "precision_real": 0.85,
    "recall_real": 0.89,
    "f1_real": 0.87,
    "f1_macro": 0.87
  },
  "confusion_matrix": {"TP": 85, "FP": 10, "TN": 89, "FN": 16}
}
```

---

## 🔧 配置参数速查

所有配置集中在 `src/radar/debate_config.py` 中：

| 模块 | 关键参数 | 说明 |
|---|---|---|
| **LLM API** | `LLM_PROVIDER`、`DEEPSEEK_API_KEY`、`ACTIVE_MODEL` | LLM 提供商选择与凭据 |
| **Tavily** | `ENABLE_TAVILY`、`TAVILY_API_KEY`、`TAVILY_SEARCH_DEPTH` | 实时网络搜索配置 |
| **辩论流程** | `FREE_ROUNDS`、`ENABLE_EVIDENCE`、`EVIDENCE_PHASE` | 辩论阶段参数 |
| **自适应检索** | `ADAPTIVE_RETRIEVAL`、`ADAPTIVE_RETRIEVAL_MAX_REFORMULATIONS` | 动态查询重写设置 |
| **评分** | `SCORING_JUDGE_ROLES`、`DIMENSIONS` | 五维度评分配置 |
| **输出** | `SAVE_DIR`、`SAVE_FMT`、`AUTO_SAVE` | 结果保存设置 |

---

## 🧪 基线方法

| 方法 | 脚本 | 说明 |
|---|---|---|
| **零样本 (ZS)** | `run_zero_shot.py` | 直接分类，无推理过程和外部证据 |
| **思维链 (CoT)** | `run_chain_of_thought.py` | 逐步推理后再给出判决 |
| **自我反思 (SR)** | `run_self_reflect.py` | 迭代式自我批判，含收敛检测 |

所有基线方法共享相同的评估流水线（`debate_metrics.py`）和输出 schema，确保公平对比。

---

## 📜 许可证

MIT License

---

## 📖 参考文献

本项目关联以下研究论文：

> [Debate-to-Detect: Reformulating Misinformation Detection as a Real-World Debate with Large Language Models (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.764/)
