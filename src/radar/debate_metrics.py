"""
共享指标计算与输出工具。

被 run_radar_batch.py / run_zero_shot.py / run_chain_of_thought.py / run_self_reflect.py 共用，
确保所有方法的 metrics.json 结构一致，便于事后对比 / leaderboard。

统一 schema（写入 *_metrics.json）::

    {
        "method": "RADAR" | "ZS" | "CoT" | "SR",
        "full_name": "...",
        "execution_summary": {
            "total_processed": int,
            "total_skipped_cached": int,
            "total_errors": int,
            "time_elapsed_minutes": float
        },
        "metrics": {
            "accuracy": float,
            "precision_fake": float,    # FAKE 视角
            "recall_fake": float,
            "f1_fake": float,
            "precision_real": float,    # REAL 视角
            "recall_real": float,
            "f1_real": float,
            "f1_macro": float           # (f1_fake + f1_real) / 2
        },
        "confusion_matrix": {
            "TP": int, "FP": int, "TN": int, "FN": int   # FAKE 当 Positive
        },
        "experiment_config": {
            "data_lang": "zh" | "en",
            "model": "...",
            "thinking_enabled": bool,
            "tavily_enabled": bool,
            "adaptive_retrieval": bool,
            "free_rounds": int
        }
    }
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1) 在线累积器（供 run loop 实时调用）
# ---------------------------------------------------------------------------
class ConfusionCounter:
    """以 FAKE 为正类的 2x2 混淆矩阵实时累积器。"""

    def __init__(self) -> None:
        self.tp = 0  # gold=FAKE, pred=FAKE
        self.fp = 0  # gold=REAL, pred=FAKE
        self.tn = 0  # gold=REAL, pred=REAL
        self.fn = 0  # gold=FAKE, pred=REAL or UNCERTAIN

    def update(self, gold: str, pred: str) -> None:
        """根据一对 (gold, pred) 更新计数。pred 不在 {REAL,FAKE} 时计入对应错误格。"""
        if gold == "FAKE":
            if pred == "FAKE":
                self.tp += 1
            else:
                self.fn += 1
        elif gold == "REAL":
            if pred == "REAL":
                self.tn += 1
            else:
                self.fp += 1
        # gold 不在 {REAL,FAKE} 的样本本来就不该出现，静默忽略。

    @property
    def n_correct(self) -> int:
        return self.tp + self.tn

    @property
    def n_total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def accuracy(self) -> float:
        return self.n_correct / self.n_total if self.n_total else 0.0


# ---------------------------------------------------------------------------
# 2) 离线指标计算
# ---------------------------------------------------------------------------
def _safe_div(a: float, b: float) -> float:
    """安全除法：b > 0 时返回 a/b，否则返回 0.0（避免 ZeroDivisionError）。"""
    return a / b if b > 0 else 0.0


def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    """从混淆矩阵算出 accuracy / per-class P/R/F1 / macro-F1。

    参数:
        tp, fp, tn, fn: 混淆矩阵四个格的计数（FAKE 为正类）。

    返回:
        dict: 包含 accuracy, precision_fake, recall_fake, f1_fake,
              precision_real, recall_real, f1_real, f1_macro 的字典。
    """
    n = tp + fp + tn + fn
    accuracy = _safe_div(tp + tn, n)

    # FAKE 视角（FAKE 当 Positive）
    precision_fake = _safe_div(tp, tp + fp)
    recall_fake = _safe_div(tp, tp + fn)
    f1_fake = _safe_div(2 * precision_fake * recall_fake,
                        precision_fake + recall_fake)

    # REAL 视角（REAL 当 Positive）
    # 直接用 TN/FN/FP 计算：REAL 的 TP=TN, FP=FN, FN=FP
    precision_real = _safe_div(tn, tn + fn)
    recall_real = _safe_div(tn, tn + fp)
    f1_real = _safe_div(2 * precision_real * recall_real,
                        precision_real + recall_real)

    f1_macro = (f1_fake + f1_real) / 2

    return {
        "accuracy": round(accuracy, 4),
        "precision_fake": round(precision_fake, 4),
        "recall_fake": round(recall_fake, 4),
        "f1_fake": round(f1_fake, 4),
        "precision_real": round(precision_real, 4),
        "recall_real": round(recall_real, 4),
        "f1_real": round(f1_real, 4),
        "f1_macro": round(f1_macro, 4),
    }


# ---------------------------------------------------------------------------
# 3) experiment_config 构建（从 config 模块自省）
# ---------------------------------------------------------------------------
def build_experiment_config(config_module) -> dict:
    """从 config 模块读取实验配置快照，方便事后对比。

    参数:
        config_module: 已导入的 debate_config 模块对象。

    返回:
        dict: 包含 data_lang, model, thinking_enabled 等配置项的字典。
    """
    return {
        "data_lang": getattr(config_module, "DATA_LANG", "?"),
        "model": getattr(config_module, "ACTIVE_MODEL", "?"),
        "thinking_enabled": getattr(config_module, "DEEPSEEK_THINKING_ENABLED", None),
        "tavily_enabled": getattr(config_module, "ENABLE_TAVILY", None),
        "adaptive_retrieval": getattr(config_module, "ADAPTIVE_RETRIEVAL", None),
        "free_rounds": getattr(config_module, "FREE_ROUNDS", None),
        "evidence_enabled": getattr(config_module, "ENABLE_EVIDENCE", None),
    }


# ---------------------------------------------------------------------------
# 4) 写入统一 schema 的 metrics.json
# ---------------------------------------------------------------------------
def write_metrics_json(
    out_path: Path,
    method: str,
    full_name: str,
    counter: ConfusionCounter,
    n_skipped: int,
    n_errors: int,
    time_elapsed_seconds: float,
    config_module,
    extra: Optional[dict] = None,
) -> dict:
    """
    把统一 schema 的 metrics 写入 out_path。返回写入的 dict（方便复用）。

    参数
    ----
    out_path: 目标文件路径（父目录会自动创建）
    method, full_name: 方法标签和全称
    counter: 实时累积的 ConfusionCounter
    n_skipped, n_errors: 缓存跳过 / 失败计数
    time_elapsed_seconds: 总耗时（秒）
    config_module: 已 import 的 config 模块（供自省）
    extra: 任何方法专属字段（如 SR 的平均迭代轮数），将合并进顶层
    """
    metrics_data = {
        "method": method,
        "full_name": full_name,
        "execution_summary": {
            "total_processed": counter.n_total + n_errors,
            "total_correct": counter.n_correct,
            "total_skipped_cached": n_skipped,
            "total_errors": n_errors,
            "time_elapsed_minutes": round(time_elapsed_seconds / 60, 2),
        },
        "metrics": compute_metrics(counter.tp, counter.fp, counter.tn, counter.fn),
        "confusion_matrix": {
            "TP": counter.tp, "FP": counter.fp,
            "TN": counter.tn, "FN": counter.fn,
        },
        "experiment_config": build_experiment_config(config_module),
    }
    if extra:
        metrics_data.update(extra)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, ensure_ascii=False, indent=2)
    return metrics_data


# ---------------------------------------------------------------------------
# 5) 终端漂亮打印（所有方法共用）
# ---------------------------------------------------------------------------
def print_summary(method: str, counter: ConfusionCounter,
                  n_skipped: int, n_errors: int,
                  time_elapsed_seconds: float) -> None:
    """在终端打印格式化的批处理完成摘要。

    包含：总处理数、缓存跳过数、错误数、Accuracy、
    FAKE/REAL 的 P/R/F1、Macro-F1、混淆矩阵、耗时。
    """
    m = compute_metrics(counter.tp, counter.fp, counter.tn, counter.fn)
    print(f"\n\n{'#' * 70}")
    print(f"  {method} Batch Complete: "
          f"{counter.n_total + n_errors} processed, "
          f"{n_skipped} cached, {n_errors} errors "
          f"in {time_elapsed_seconds/60:.2f}m")
    print(f"{'-' * 70}")
    print(f"  Accuracy        : {m['accuracy']*100:.2f}%")
    print(f"  F1 (FAKE)       : {m['f1_fake']*100:.2f}%   "
          f"P={m['precision_fake']*100:.2f}%  R={m['recall_fake']*100:.2f}%")
    print(f"  F1 (REAL)       : {m['f1_real']*100:.2f}%   "
          f"P={m['precision_real']*100:.2f}%  R={m['recall_real']*100:.2f}%")
    print(f"  Macro-F1        : {m['f1_macro']*100:.2f}%")
    print(f"  Confusion Matrix: "
          f"TP={counter.tp}  FP={counter.fp}  "
          f"TN={counter.tn}  FN={counter.fn}")
    print(f"{'#' * 70}")
