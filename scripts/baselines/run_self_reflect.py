"""
Baseline 3/3: 自我反思（Self-Reflect, SR）—— 并发优化版

在原本迭代式自我批判循环的基础上，引入线程池并发处理多条样本，充分利用 API
的并发调用能力，显著缩短总运行时间。

迭代逻辑保持不变：
  Round 1:  LLM 给出初步判决和推理。
  Round 2+: LLM 对之前的推理进行批判，决定维持或修正，直到收敛或达到 MAX_ROUNDS。

并发设计要点：
  - 使用 ThreadPoolExecutor 同时发送多个 API 请求（IO 密集型，Python 线程适用）。
  - 每个线程独立完成一条样本的全部迭代轮次，并将结果写入独立的 JSON 文件。
  - 主线程收集已完成 future 的结果，按完成顺序序列化输出到索引和错误日志，
    因此无需额外加锁，统计计数器也全部在主线程更新。

参考文献: Madaan et al. 2023, "Self-Refine: Iterative Refinement with Self-Feedback"
"""

import argparse
import json
import re
import sys
import time
import traceback
import logging     # 日志模块
import concurrent.futures   # 提供线程池和 Future 接口
import backoff              # 指数退避重试装饰器（应对偶发的 5xx/429）
from pathlib import Path

from openai import (
    OpenAI,
    RateLimitError,
    APIError,
    APIConnectionError,
    APITimeoutError,
)

# 定位项目根目录和 src/radar/ 包路径
_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root / "src" / "radar"))
parent_dir = _project_root
import debate_config as config
import debate_metrics as metrics_utils        # 共享的指标计算 / 输出工具
from log_config import setup_logging

logger = logging.getLogger(__name__)

# 方法名称与输出路径
METHOD_NAME = "SR"

# 将基础输出目录统一设为 results/baselines，保持整个项目的输出整洁一致
BASE_RESULTS_DIR = parent_dir / "results" / "baselines"
RESULTS_DIR = BASE_RESULTS_DIR / METHOD_NAME

# 将日志和索引文件也放到该目录下，保持整洁
INDEX_PATH = BASE_RESULTS_DIR / "baseline_sr_index.jsonl"
ERRORS_PATH = BASE_RESULTS_DIR / "baseline_sr_errors.log"

# 自我反思循环上限。根据文献经验，3次迭代通常是典型的收敛点。
MAX_ROUNDS = 3

# ---------------------------------------------------------------------------
# 提示词模板
# ---------------------------------------------------------------------------
SR_INITIAL_SYSTEM_PROMPT = (
    "You are a professional fact-checker. Your job is to determine whether a news claim "
    "is REAL or FAKE. Reason step by step using your own knowledge, then give a final verdict.\n\n"
    "Definitions for classification:\n"
    "- REAL: The claim is factually accurate, supported by evidence, and presented in the correct context.\n"
    "- FAKE: The claim is fabricated, contains manipulated content, takes facts wildly out of context to mislead, or makes definitively false assertions.\n\n"
    "CRUCIAL RULE AGAINST BIAS:\n"
    "Do NOT classify a claim as FAKE simply because you lack the specific internal knowledge to verify every minor detail. "
    "You must only classify a claim as FAKE if you recall specific, reliable facts that explicitly CONTRADICT the claim.\n\n"
    "Output protocol -- structure your response in exactly this format:\n"
    "Reasoning: <your step-by-step deconstruction and verification, 3-6 sentences>\n"
    "Verdict: <REAL or FAKE>\n\n"
    "The Verdict line must be the LAST line, and must contain only the single word REAL or FAKE."
)

SR_INITIAL_USER_TEMPLATE = (
    "Claim: \"\"\"{news}\"\"\"\n\n"
    "Let's verify this claim systematically:\n"
    "1. Deconstruct: Break down the claim into verifiable sub-questions.\n"
    "2. Fact-Check: Answer each sub-question based on your internal knowledge.\n"
    "3. Synthesize: Assess whether the core assertion holds true based on the sub-answers.\n\n"
    "Now, provide your reasoning and final verdict."
)

# ---------------------------------------------------------------------------
# 提示词模板 (基于严格事实底线约束的 Self-Reflect)
# ---------------------------------------------------------------------------
SR_REFLECT_SYSTEM_PROMPT = (
    "You are a highly rigorous fact-checker performing self-reflection on a previous judgment. "
    "Your objective is to identify catastrophic logical flaws or distinct factual contradictions in your previous reasoning.\n\n"
    "CRITICAL REFLECTION RULES:\n"
    "1. Avoid Over-correction: Do NOT change a verdict simply out of doubt or because you lack complete knowledge of minor details. Absence of evidence is not evidence of falsity.\n"
    "2. Burden of Proof: To change a REAL verdict to FAKE, you must identify a specific, definitive historical or factual reality that directly contradicts the claim.\n"
    "3. Affirmation: If your previous reasoning contains no definitive factual errors, you must confidently stand by it.\n\n"
    "Output protocol -- structure your response in exactly this format:\n"
    "Critique: <Identify specifically if there is a definitive factual error or logical leap in the previous reasoning. If none, state 'No definitive errors found.' -- 2-4 sentences>\n"
    "Reasoning: <Your updated reasoning, or confident reaffirmation of the previous reasoning -- 3-6 sentences>\n"
    "Verdict: <REAL or FAKE>\n"
    "Status: <CONVERGED if you are confident no further revision is needed, otherwise CONTINUE>\n\n"
    "The Verdict and Status lines must each contain only the listed keyword."
)

SR_REFLECT_USER_TEMPLATE = (
    "Claim: \"\"\"{news}\"\"\"\n\n"
    "Your previous reasoning was:\n{prev_reasoning}\n\n"
    "Your previous verdict was: {prev_verdict}\n\n"
    "Critique your previous reasoning based on the CRITICAL REFLECTION RULES. "
    "If you lack strong contradictory evidence, maintain the previous verdict and output Status: CONVERGED."
)

# 全局 OpenAI 客户端（线程安全，可在多线程中共享使用）
_client = OpenAI(api_key=config.ACTIVE_API_KEY, base_url=config.ACTIVE_API_BASE)


def _provider_extra() -> dict:
    """根据配置返回 DeepSeek 特有的 thinking 控制参数。"""
    if config.LLM_PROVIDER == "deepseek":
        return {"extra_body": {"thinking": {
            "type": "enabled" if config.DEEPSEEK_THINKING_ENABLED else "disabled"
        }}}
    return {}


@backoff.on_exception(
    backoff.expo,
    (RateLimitError, APIError, APIConnectionError, APITimeoutError),
    max_tries=8,
    jitter=backoff.full_jitter,
)
def _call(messages: list, max_tokens: int = 1024) -> tuple[str, dict]:
    """
    执行一次 LLM 对话调用，封装了模型参数和提供商特殊设置。
    该函数是线程安全的，因为每个请求独立且客户端是无状态的 HTTP 调用。
    带有 backoff 退避重试，应对偶发的 RateLimitError / 网络抖动。

    返回:
        (raw_response, usage_dict)
    """
    kwargs = dict(
        model=config.ACTIVE_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=max_tokens,
    )
    kwargs.update(_provider_extra())
    resp = _client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
    }
    return raw, usage


def _grab_field(text: str, field: str) -> str:
    """从结构化回复中提取多行字段值（如 "Reasoning: ..."）。

    正则策略：匹配 "Field:" 后的所有内容，直到遇到下一个字段边界
    （即行首出现 "AnotherField:" 模式）或文本末尾。
    """
    # 正则：(?i)不区分大小写 (?m)多行模式 (.+?)非贪婪匹配
    # 前瞻断言：\n[A-Z][a-zA-Z]+\s*[:：] 匹配下一个字段的起始行
    m = re.search(
        rf"(?im)^\s*{re.escape(field)}\s*[:：]\s*(.+?)(?=\n[A-Z][a-zA-Z]+\s*[:：]|\Z)",
        text, re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def _grab_keyword(text: str, field: str, vocab: tuple) -> str:
    """从结构化回复中提取单关键词字段（如 "Verdict: REAL"）。

    参数:
        text: 模型原始回复。
        field: 字段名（如 "Verdict", "Status"）。
        vocab: 允许的关键词元组（如 ("REAL", "FAKE")）。

    返回:
        str: 匹配到的关键词（大写），未匹配则返回空字符串。
    """
    # 正则：\** 匹配可选的 Markdown 加粗标记 **REAL**
    m = re.search(
        rf"(?im)^\s*{re.escape(field)}\s*[:：]\s*\**\s*({'|'.join(vocab)})\b",
        text,
    )
    return m.group(1).upper() if m else ""


def parse_initial(raw: str) -> dict:
    """解析初始轮（Round 1）的输出。

    提取 Reasoning 和 Verdict；若 Verdict 未匹配则回退到全文搜索。

    返回:
        dict: 包含 reasoning, verdict, raw 的字典。
    """
    reasoning = _grab_field(raw, "Reasoning")
    verdict = _grab_keyword(raw, "Verdict", ("REAL", "FAKE")) or "UNCERTAIN"
    # 回退：在全文中搜索最后一次出现的 REAL 或 FAKE
    if verdict == "UNCERTAIN":
        finds = list(re.finditer(r"\b(REAL|FAKE)\b", raw, re.IGNORECASE))
        if finds:
            verdict = finds[-1].group(1).upper()
    return {"reasoning": reasoning or raw.strip(), "verdict": verdict, "raw": raw}


def parse_reflect(raw: str) -> dict:
    """解析反思轮（Round 2+）的输出。

    提取 Critique、Reasoning、Verdict 和 Status（CONVERGED/CONTINUE）。

    返回:
        dict: 包含 critique, reasoning, verdict, status, raw 的字典。
    """
    critique = _grab_field(raw, "Critique")
    reasoning = _grab_field(raw, "Reasoning")
    verdict = _grab_keyword(raw, "Verdict", ("REAL", "FAKE")) or "UNCERTAIN"
    status = _grab_keyword(raw, "Status", ("CONVERGED", "CONTINUE")) or "CONTINUE"
    # 回退策略同 parse_initial
    if verdict == "UNCERTAIN":
        finds = list(re.finditer(r"\b(REAL|FAKE)\b", raw, re.IGNORECASE))
        if finds:
            verdict = finds[-1].group(1).upper()
    return {
        "critique": critique,
        "reasoning": reasoning or raw.strip(),
        "verdict": verdict,
        "status": status,
        "raw": raw,
    }


def per_sample_path(sample_id: str) -> Path:
    """为样本 ID 生成安全的文件路径。"""
    safe_id = sample_id.replace("/", "_").replace("\\", "_")
    return RESULTS_DIR / f"{safe_id}.json"


def run_one(record: dict) -> dict:
    """
    在单条样本上执行完整的自我反思循环（此函数将在线程池中并发执行）。
    每个线程独立完成：缓存检查 → 初始推理 → 多轮反思 → 写入结果文件。
    由于不同样本写入不同的文件，不存在文件写入冲突。

    返回:
        dict: 包含 id, pred, n_iter 等字段的摘要信息。
    """
    sample_id = record["id"]
    out_path = per_sample_path(sample_id)

    # 断点续跑：结果文件已存在则直接读取
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            return {
                "id": sample_id, "method": METHOD_NAME,
                "gold": record["gold_label"], "pred": existing.get("verdict"),
                "skipped": True,
                "n_iter": existing.get("n_iterations", 0)
            }
        except Exception:
            pass

    iterations = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    # ---- 第1轮：初始推理 ----
    raw0, usage0 = _call([
        {"role": "system", "content": SR_INITIAL_SYSTEM_PROMPT},
        {"role": "user", "content": SR_INITIAL_USER_TEMPLATE.format(news=record["text"])},
    ])
    parsed = parse_initial(raw0)
    iterations.append({"round": 1, "kind": "initial", **parsed, "usage": usage0})
    total_usage["prompt_tokens"] += usage0["prompt_tokens"]
    total_usage["completion_tokens"] += usage0["completion_tokens"]

    current_reasoning = parsed["reasoning"]
    current_verdict = parsed["verdict"]

    # ---- 第2..MAX_ROUNDS轮：自我反思 ----
    for r in range(2, MAX_ROUNDS + 1):
        raw_r, usage_r = _call([
            {"role": "system", "content": SR_REFLECT_SYSTEM_PROMPT},
            {"role": "user", "content": SR_REFLECT_USER_TEMPLATE.format(
                news=record["text"],
                prev_reasoning=current_reasoning,
                prev_verdict=current_verdict,
            )},
        ])
        ref = parse_reflect(raw_r)
        iterations.append({"round": r, "kind": "reflect", **ref, "usage": usage_r})
        total_usage["prompt_tokens"] += usage_r["prompt_tokens"]
        total_usage["completion_tokens"] += usage_r["completion_tokens"]

        current_reasoning = ref["reasoning"] or current_reasoning
        current_verdict = ref["verdict"] if ref["verdict"] != "UNCERTAIN" else current_verdict

        if ref["status"] == "CONVERGED":
            break

    final_verdict = current_verdict or "UNCERTAIN"
    payload = {
        "id": sample_id,
        "news_text": record["text"],
        "gold_label": record["gold_label"],
        "raw_label": record["raw_label"],
        "platform": record["platform"],
        "publish_time": record["publish_time"],
        "method": METHOD_NAME,
        "verdict": final_verdict,
        "iterations": iterations,
        "n_iterations": len(iterations),
        "usage_total": total_usage,
    }
    # 写入独立的 JSON 文件（不同样本文件不同，因此线程安全）
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    return {
        "id": sample_id, "method": METHOD_NAME,
        "gold": record["gold_label"], "pred": final_verdict,
        "n_iter": len(iterations), "skipped": False,
    }


def main():
    """
    主函数：使用线程池并发处理每条样本。
    计算 Accuracy, Precision, Recall, F1 等详细评估指标，并将结果保存为 JSON 文件。
    """
    setup_logging()

    ap = argparse.ArgumentParser(description=f"Baseline {METHOD_NAME} runner (Concurrent).")
    ap.add_argument("--in", dest="inp", required=True,
                    help="输入的 JSONL 文件路径")
    ap.add_argument("--limit", type=int, default=None,
                    help="限制处理的样本数（快速测试）")
    ap.add_argument("--start", type=int, default=0,
                    help="从第几条开始（断点续跑）")
    ap.add_argument("--workers", type=int, default=8,
                    help="并发线程数 (默认: 8)")
    args = ap.parse_args()

    inp = Path(args.inp)
    if not inp.exists():
        sys.exit(f"[FAIL] Input not found: {inp}")

    print(f"[Step 1/4] Loading dataset...")
    records = [json.loads(l) for l in inp.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.start:
        records = records[args.start:]
    if args.limit:
        records = records[:args.limit]

    print(f"[Step 2/4] Preparing output directories...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 统计计数器初始化 ----------
    # 用 metrics_utils.ConfusionCounter 与 RADAR 端共享同一口径
    counter = metrics_utils.ConfusionCounter()
    n_skipped = n_errors = 0
    iter_counts = []     # SR 专属：记录每条样本实际跑了多少轮（含 initial）
    t_start = time.time()

    print(f"[Step 3/4] Running {METHOD_NAME} on {len(records)} samples...")

    # 索引和错误日志以追加模式打开，由主线程统一写入（无并发写入）
    with open(INDEX_PATH, "a", encoding="utf-8") as idx, \
            open(ERRORS_PATH, "a", encoding="utf-8") as err:

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_rec = {executor.submit(run_one, rec): rec for rec in records}

            for i, future in enumerate(concurrent.futures.as_completed(future_to_rec), 1):
                rec = future_to_rec[future]
                sid = rec["id"]
                try:
                    s = future.result()
                    if s["skipped"]:
                        n_skipped += 1

                    gold = s["gold"]
                    pred = s["pred"]
                    counter.update(gold, pred)
                    if "n_iter" in s and isinstance(s["n_iter"], int):
                        iter_counts.append(s["n_iter"])

                    # 写入索引行
                    idx.write(json.dumps(s, ensure_ascii=False) + "\n")
                    idx.flush()

                    tag = "(cached)" if s["skipped"] else f"({s.get('n_iter', '?')} iters)"
                    ok = "[OK]" if pred == gold else "[MISMATCH]"

                    msg = (f"[{i}/{len(records)}] {sid} gold={gold} "
                           f"-> pred={pred} {ok} {tag}")
                    print(msg)
                    # 已删除显式 sleep —— 限流防护改由 _call 上的 backoff 接管

                except Exception as e:
                    n_errors += 1
                    err.write(f"[{sid}] {type(e).__name__}: {e}\n"
                              f"{traceback.format_exc()}\n---\n")
                    err.flush()
                    logger.error(f"[{i}/{len(records)}] FAILED {sid} ({type(e).__name__}: {e})")

    # ---------- 计算并保存最终评估指标（统一 schema + SR 专属字段）----------
    print(f"[Step 4/4] Saving metrics...")
    elapsed = time.time() - t_start
    metrics_path = BASE_RESULTS_DIR / f"baseline_{METHOD_NAME.lower()}_metrics.json"
    avg_iter = sum(iter_counts) / len(iter_counts) if iter_counts else 0.0
    sr_extra = {
        "sr_specific": {
            "max_rounds": MAX_ROUNDS,
            "avg_iterations_per_sample": round(avg_iter, 2),
            "n_samples_with_iter_data": len(iter_counts),
        }
    }
    metrics_utils.write_metrics_json(
        out_path=metrics_path,
        method=METHOD_NAME,
        full_name="Self-Reflect baseline",
        counter=counter,
        n_skipped=n_skipped,
        n_errors=n_errors,
        time_elapsed_seconds=elapsed,
        config_module=config,
        extra=sr_extra,
    )

    # ---------- 终端漂亮打印 ----------
    metrics_utils.print_summary(METHOD_NAME, counter, n_skipped, n_errors, elapsed)
    print(f"  Avg iterations / sample: {avg_iter:.2f}  (max={MAX_ROUNDS})")
    print(f"[SAVED] Metrics successfully saved to: {metrics_path}\n")


if __name__ == "__main__":
    main()