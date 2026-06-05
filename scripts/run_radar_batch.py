"""
批量运行 RADAR（Retrieval-Augmented Debate with Adaptive Reasoning）系统，
处理 JSONL 数据集中的每一条新闻声明。

RADAR 是一个集成了自适应机制与外部证据检索的多智能体辩论框架。
对每条新闻，系统将进行一次包含多智能体辩论、证据检索与法官判决的完整流程。

目录结构：
  results/RADAR/              （主输出目录）
  ├── RADAR/                  （每条样本的详细结果 JSON）
  ├── radar_index.jsonl       （累计索引摘要）
  ├── radar_metrics.json      （整体评估指标）
  └── errors.log              （错误日志）

单条样本处理失败不会导致批处理中断——错误会被记录到 errors.log，
循环继续处理后续样本。这对于 200+ 样本运行时 DeepSeek 或 Tavily 偶发的
网络波动/超时非常重要。

用法（从项目根目录运行）:
    python scripts/run_radar_batch.py --in data/mcfend_test.jsonl --limit 6     # 快速测试
    python scripts/run_radar_batch.py --in data/mcfend_test.jsonl               # 完整运行
    python scripts/run_radar_batch.py --in data/mcfend_test.jsonl --lang en     # 英文检索
"""

import argparse
import json
import logging
import sys
import os
import time
import traceback
from pathlib import Path

# 防御性路径挂载：确保能正确导入 src/radar/ 包下的核心模块
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src" / "radar"))

from log_config import setup_logging
import debate_config
import debate_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 路径辅助函数
# ---------------------------------------------------------------------------
def per_sample_path(sample_id: str, results_dir: Path) -> Path:
    """根据样本 ID 生成安全的文件系统路径（将 / 和 \\ 替换为 _）。"""
    safe_id = sample_id.replace("/", "_").replace("\\", "_")
    return results_dir / f"{safe_id}.json"


# ---------------------------------------------------------------------------
# 单条样本驱动函数
# ---------------------------------------------------------------------------
def run_one(record: dict, results_dir: Path, sleep: float) -> dict:
    """对单条新闻声明执行一次完整的 RADAR 多智能体辩论，并返回摘要结果。

    步骤：检查缓存 -> 初始化 Debate -> 执行辩论 -> 构造输出 -> 保存 JSON。

    参数:
        record: 来自 JSONL 的一行，包含 id, text, gold_label 等字段。
        results_dir: 存放每条样本详细 JSON 的目录。
        sleep: 每次智能体调用后的休眠秒数。

    返回:
        dict: 包含 id, gold, pred, scores, skipped 的摘要字典。
    """
    from debate_engine import Debate

    sample_id = record["id"]
    out_path = per_sample_path(sample_id, results_dir)

    # ---------- 断点续跑保护 ----------
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            return {
                "id": sample_id,
                "gold": record["gold_label"],
                "pred": existing.get("verdict"),
                "scores": existing.get("scores", {}),
                "skipped": True,
            }
        except Exception:
            pass  # 缓存文件损坏则重新执行

    # ---------- 运行 RADAR ----------
    debate = Debate(model_name=debate_config.ACTIVE_MODEL, T=0.7, sleep=sleep)

    # 临时关闭自动保存，辩论结束后手动构建 payload 以便使用固定文件名
    import debate_engine as engine_mod
    saved_auto = engine_mod.AUTO_SAVE
    engine_mod.AUTO_SAVE = False
    try:
        debate.run(news_text=record["text"], news_path=Path(f"{sample_id}.txt"))
    finally:
        engine_mod.AUTO_SAVE = saved_auto

    # ---------- 构造详细输出载荷 ----------
    payload = {
        "id": sample_id,
        "news_text": record["text"],
        "gold_label": record["gold_label"],
        "raw_label": record["raw_label"],
        "platform": record["platform"],
        "publish_time": record["publish_time"],
        "domain": getattr(debate, "domain", "UNKNOWN"),
        "profiles": getattr(debate, "profiles", {}),
        "evidence_data": getattr(debate, "evidence_data", None) if debate_config.ENABLE_EVIDENCE else None,
        "adaptive_retrieval": {
            "enabled": debate_config.ADAPTIVE_RETRIEVAL,
            "log": getattr(debate, "_reformulation_log", []),
            "final_queries": dict(getattr(debate, "_current_query", {})),
            "reformulations_used": dict(getattr(debate, "_reformulation_count", {})),
        },
        "scores": getattr(debate, "last_scores", None),
        "verdict": getattr(debate, "last_verdict", None),
        "summary": getattr(debate, "last_summary", None),
        "transcript": getattr(debate, "transcript", []),
    }

    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    return {
        "id": sample_id,
        "gold": record["gold_label"],
        "pred": payload["verdict"],
        "scores": payload["scores"],
        "skipped": False,
    }


# ---------------------------------------------------------------------------
# 批量运行主函数
# ---------------------------------------------------------------------------
def main():
    """解析命令行参数，读取数据，逐条调用 RADAR，输出索引和性能指标。"""
    ap = argparse.ArgumentParser(
        description="Batch-run RADAR over a JSONL dataset."
    )
    ap.add_argument("--in", dest="inp", required=True,
                    help="输入的 JSONL 文件路径")
    ap.add_argument("--results-dir", default="results/RADAR/RADAR",
                    help="每条样本详细 JSON 的输出目录")
    ap.add_argument("--index", default="results/RADAR/radar_index.jsonl",
                    help="每行一条样本的摘要日志文件")
    ap.add_argument("--errors", default="results/RADAR/errors.log",
                    help="记录单条失败详情的日志文件")
    ap.add_argument("--limit", type=int, default=None,
                    help="只处理前 N 条样本（用于快速测试）")
    ap.add_argument("--start", type=int, default=0,
                    help="跳过前 N 条样本（用于从中间断点续跑）")
    ap.add_argument("--sleep", type=float, default=0.5,
                    help="智能体每次调用间的休眠秒数")
    ap.add_argument("--lang", choices=['en', 'zh'], default='zh',
                    help="数据集语言 (en 或 zh)，影响维基百科检索接口")
    ap.add_argument("--log-level", default="INFO",
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="日志级别（默认 INFO）")

    args = ap.parse_args()

    # 初始化日志
    setup_logging(level=getattr(logging, args.log_level))

    # 将语言参数注入全局配置
    debate_config.DATA_LANG = args.lang

    # ---------- [1/4] 加载数据 ----------
    print(f"[Step 1/4] Loading dataset...")
    inp = Path(args.inp)
    if not inp.exists():
        sys.exit(f"[ERROR] Input not found: {inp}")

    records = [json.loads(line) for line in inp.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.start:
        records = records[args.start:]
    if args.limit:
        records = records[:args.limit]
    print(f"  Loaded {len(records)} samples (lang={debate_config.DATA_LANG.upper()})")

    # ---------- [2/4] 准备输出目录 ----------
    print(f"[Step 2/4] Preparing output directories...")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    index_path = Path(args.index)
    errors_path = Path(args.errors)
    print(f"  Results:  {results_dir}/")
    print(f"  Index:    {index_path}")
    print(f"  Errors:   {errors_path}")

    # ---------- [3/4] 逐条运行辩论 ----------
    print(f"[Step 3/4] Running RADAR debate on {len(records)} samples...")
    counter = debate_metrics.ConfusionCounter()
    n_skipped = n_errors = 0
    t_start = time.time()

    with open(index_path, "a", encoding="utf-8") as idx_f, \
         open(errors_path, "a", encoding="utf-8") as err_f:
        for i, rec in enumerate(records, 1):
            sid = rec["id"]
            print(f"\n{'=' * 60}")
            print(f"[{i}/{len(records)}] {sid}  gold={rec['gold_label']}")
            print(f"  text: {rec['text'][:80]}...")

            try:
                summary = run_one(rec, results_dir, sleep=args.sleep)
                if summary["skipped"]:
                    n_skipped += 1

                gold = summary["gold"]
                pred = summary["pred"]
                counter.update(gold, pred)

                idx_f.write(json.dumps(summary, ensure_ascii=False) + "\n")
                idx_f.flush()

                elapsed = time.time() - t_start
                eta = elapsed / i * (len(records) - i)
                tag = " (cached)" if summary["skipped"] else ""
                match = "[OK]" if pred == gold else "[MISMATCH]"

                print(f"  Result: pred={pred}  gold={gold}  {match}{tag}")
                print(f"  Progress: {counter.n_correct}/{counter.n_total} "
                      f"({counter.accuracy*100:.1f}%) | "
                      f"Elapsed {elapsed/60:.1f}m | ETA {eta/60:.1f}m")

            except KeyboardInterrupt:
                print(f"\n[INTERRUPTED] Progress saved. Re-run the same command to resume.")
                break
            except Exception as e:
                n_errors += 1
                err_msg = f"[{sid}] {type(e).__name__}: {e}\n{traceback.format_exc()}"
                err_f.write(err_msg + "\n---\n")
                err_f.flush()
                print(f"  [FAILED] {type(e).__name__}: {e} (logged, continuing)")

    # ---------- [4/4] 保存评估指标 ----------
    print(f"\n[Step 4/4] Saving evaluation metrics...")
    elapsed = time.time() - t_start
    metrics_path = results_dir.parent / "radar_metrics.json"
    debate_metrics.write_metrics_json(
        out_path=metrics_path,
        method="RADAR",
        full_name="Retrieval-Augmented Debate with Adaptive Reasoning",
        counter=counter,
        n_skipped=n_skipped,
        n_errors=n_errors,
        time_elapsed_seconds=elapsed,
        config_module=debate_config,
    )

    debate_metrics.print_summary("RADAR", counter, n_skipped, n_errors, elapsed)
    print(f"\nOutput files:")
    print(f"  Detailed JSONs:  {results_dir}/")
    print(f"  Index summary:   {index_path}")
    print(f"  Metrics:         {metrics_path}")
    if n_errors:
        print(f"  Error log:       {errors_path}")


if __name__ == "__main__":
    main()
