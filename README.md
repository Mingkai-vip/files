# RADAR: Retrieval-Augmented Debate with Adaptive Reasoning

Version 2.0 (Evidence-Based)

[中文版](README_CN.md)

---

## 📌 Introduction

RADAR is a **multi-agent debate framework for fake news detection** that reformulates misinformation detection as a structured real-world debate. The system is inspired by the principle that "the truth becomes clearer from debate."

### Core Design

The system orchestrates multiple LLM-based agents in a structured debate:

- **Affirmative Agents** — argue that the news claim is true
- **Negative Agents** — argue that the news claim is false
- **Judge Agents** — evaluate arguments from five dimensions (factual accuracy, source reliability, reasoning consistency, clarity, and ethical responsibility) and deliver the final verdict

### Key Features

| Feature | Description |
|---|---|
| **Multi-Agent Debate** | Four-phase structured debate: Opening → Rebuttal → Free → Closing |
| **Evidence Retrieval** | Dual-source evidence from Wikipedia (static knowledge) and Tavily (real-time web search) |
| **Adaptive Retrieval** | Dynamic query rewriting during Free Debate phase (inspired by Tool-MAD framework) |
| **Domain-Aware Profiles** | Automatic domain detection and role-specific professional background generation |
| **Multi-Dimensional Scoring** | Five independent judges evaluate from different dimensions |
| **Debate Integrity Rules** | Anti-fabrication constraints to prevent hallucinated citations |

### Architecture Overview

```
                    ┌─────────────────────────────────────┐
                    │         debate_config.py             │
                    │   (Prompts, Parameters, API Keys)    │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │         debate_engine.py             │
                    │   Debate.run():                      │
                    │   1. Domain Detection & Profiles     │
                    │   2. Evidence Gathering              │
                    │   3. Multi-Phase Debate              │
                    │   4. Scoring & Verdict               │
                    └──┬──────────┬───────────┬───────────┘
                       │          │           │
            ┌──────────▼──┐ ┌────▼────┐ ┌────▼──────────┐
            │ llm_agent.py│ │evidence │ │debate_metrics │
            │  (Agent ×N) │ │_system  │ │  (Scoring)    │
            └──────┬──────┘ └────┬────┘ └───────────────┘
                   │             │
            ┌──────▼──────┐ ┌───▼────────────────────┐
            │token_utils  │ │ Wikipedia API + Tavily  │
            │(Token Count)│ │ (Dual-Source Retrieval) │
            └─────────────┘ └────────────────────────┘
```

> **Note**: The code includes simplified prompts for demonstration. For production use, it is recommended to use stronger models with more detailed and structured prompts.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Key dependencies: `openai`, `backoff`, `tiktoken`, `requests`, `tavily-python` (optional, for real-time search).

### 2. Configure API Keys

Edit `src/radar/debate_config.py` to set your API credentials:

```python
# DeepSeek configuration
DEEPSEEK_API_KEY: str = "your-deepseek-api-key"
DEEPSEEK_API_BASE: str = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL: str = "deepseek-chat"

# Tavily configuration (optional, for real-time web search)
ENABLE_TAVILY: bool = True
TAVILY_API_KEY: str = "your-tavily-api-key"
```

### 3. Prepare Data

Place your JSONL dataset in the `data/` directory. Each line should contain:

```json
{
  "id": "news_001",
  "text": "The news claim to be verified...",
  "gold_label": "FAKE",
  "raw_label": "谣言",
  "platform": "weibo",
  "publish_time": "2023/2/2"
}
```

### 4. Run Experiments

**Single-sample smoke test** (validates the full pipeline):
```bash
python scripts/run_radar_sample.py
```

**Batch-run RADAR** over a dataset:
```bash
python scripts/run_radar_batch.py --in data/mcfend_test.jsonl --limit 10    # Quick test
python scripts/run_radar_batch.py --in data/mcfend_test.jsonl               # Full run
python scripts/run_radar_batch.py --in data/mcfend_test.jsonl --lang en     # English retrieval
```

**Run baseline methods**:
```bash
python scripts/baselines/run_zero_shot.py --in data/mcfend_test.jsonl
python scripts/baselines/run_chain_of_thought.py --in data/mcfend_test.jsonl
python scripts/baselines/run_self_reflect.py --in data/mcfend_test.jsonl
```

**Analyze and compare results**:
```bash
# Single method analysis
python scripts/analyze_debate_results.py --in results/RADAR/RADAR

# Multi-method comparison
python scripts/analyze_debate_results.py --compare \
    RADAR=results/RADAR/RADAR \
    ZS=results/baselines/ZS \
    CoT=results/baselines/CoT \
    SR=results/baselines/SR
```

### 5. View Results

All results are saved under `results/`:

```
results/
├── RADAR/                          # RADAR batch outputs
│   ├── RADAR/                      #   Per-sample result JSONs
│   ├── radar_index.jsonl           #   Summary index (one line per sample)
│   ├── radar_metrics.json          #   Aggregate metrics (Accuracy, F1, etc.)
│   └── errors.log                  #   Failed sample details
├── baselines/                      # Baseline method outputs
│   ├── ZS/ CoT/ SR/               #   Per-sample result JSONs
│   └── baseline_*_metrics.json     #   Aggregate metrics per method
└── report.md                       # Generated by analyze_debate_results.py
```

---

## 📂 Project Structure

```
RADAR/
├── src/radar/                      # Core source code (Python package)
│   ├── __init__.py
│   ├── debate_config.py            #   Configuration (API keys, prompts, parameters)
│   ├── debate_engine.py            #   Multi-agent debate engine (Debate class)
│   ├── llm_agent.py                #   LLM agent wrapper (retry, memory compression)
│   ├── evidence_system.py          #   Evidence retrieval (Wikipedia + Tavily)
│   ├── debate_metrics.py           #   Metrics computation & output utilities
│   └── token_utils.py              #   Token counting & context window utilities
│
├── scripts/                        # Execution scripts (entry points)
│   ├── run_radar_batch.py          #   Batch-run RADAR over JSONL dataset
│   ├── run_radar_sample.py         #   Single-sample end-to-end smoke test
│   ├── analyze_debate_results.py   #   Results analysis & method comparison
│   ├── test_tavily_api.py          #   Tavily API connectivity test
│   └── baselines/                  #   Baseline method runners
│       ├── run_zero_shot.py        #     Zero-Shot baseline
│       ├── run_chain_of_thought.py #     Chain-of-Thought baseline
│       ├── run_self_reflect.py     #     Self-Reflect baseline
│       └── plot_baseline_comparison.py  # Baseline comparison visualization
│
├── analysis/                       # Data analysis & visualization
│   ├── scripts/
│   │   ├── length/                 #   Text length statistics scripts
│   │   └── compare/                #   Length distribution comparison scripts
│   └── output/                     #   Generated figures & tables
│       ├── length/                 #   Length distribution plots & CSVs
│       └── compare/                #   Comprehensive comparison plots & CSVs
│
├── data/                           # Dataset files (not tracked by git)
├── results/                        # Experiment results (not tracked by git)
├── docs/                           # Documentation
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 📊 Output Format

### Per-Sample Result JSON

```json
{
  "id": "news_001",
  "news_text": "Apple will release a new quantum computer next year.",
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

### Aggregate Metrics JSON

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

## 🔧 Configuration Reference

All configuration is centralized in `src/radar/debate_config.py`:

| Section | Key Parameters | Description |
|---|---|---|
| **LLM API** | `LLM_PROVIDER`, `DEEPSEEK_API_KEY`, `ACTIVE_MODEL` | LLM provider selection and credentials |
| **Tavily** | `ENABLE_TAVILY`, `TAVILY_API_KEY`, `TAVILY_SEARCH_DEPTH` | Real-time web search configuration |
| **Debate** | `FREE_ROUNDS`, `ENABLE_EVIDENCE`, `EVIDENCE_PHASE` | Debate flow parameters |
| **Adaptive** | `ADAPTIVE_RETRIEVAL`, `ADAPTIVE_RETRIEVAL_MAX_REFORMULATIONS` | Dynamic query rewriting settings |
| **Scoring** | `SCORING_JUDGE_ROLES`, `DIMENSIONS` | Five-dimension scoring configuration |
| **Output** | `SAVE_DIR`, `SAVE_FMT`, `AUTO_SAVE` | Result saving settings |

---

## 🧪 Baseline Methods

| Method | Script | Description |
|---|---|---|
| **Zero-Shot (ZS)** | `run_zero_shot.py` | Direct classification without reasoning or evidence |
| **Chain-of-Thought (CoT)** | `run_chain_of_thought.py` | Step-by-step reasoning before verdict |
| **Self-Reflect (SR)** | `run_self_reflect.py` | Iterative self-critique with convergence detection |

All baselines share the same evaluation pipeline (`debate_metrics.py`) and output schema, enabling fair comparison.

---

## 📜 License

MIT License

---

## 📖 Reference

This project is associated with the following research paper:

> [Debate-to-Detect: Reformulating Misinformation Detection as a Real-World Debate with Large Language Models (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.764/)
