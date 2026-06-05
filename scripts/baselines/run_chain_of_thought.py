"""
Baseline 2/3: 思维链提示（Chain-of-Thought, CoT）

引导 LLM 在单次调用中逐步推理，然后给出最终判决。不使用外部证据，
也不进行多轮迭代优化 —— 仅通过“让我们逐步思考”的结构化输出协议
来激发模型的推理能力。

参考文献: Wei et al. 2022, "Chain-of-Thought Prompting Elicits Reasoning
in Large Language Models"。该方法被作为一个基线方法。

用法（从项目根目录运行）:
    python scripts/baselines/run_chain_of_thought.py --in data/mcfend_test.jsonl --limit 6   # 小规模测试
    python scripts/baselines/run_chain_of_thought.py --in data/mcfend_test.jsonl             # 完整运行
    python scripts/baselines/run_chain_of_thought.py --in data/mcfend_test.jsonl --workers 10 # 指定10个并发线程运行

输出:
    results/baselines/CoT/<news_id>.json                 细化到每条样本的结果
    results/baselines/baseline_cot_index.jsonl           运行过程的累计索引
    results/baselines/baseline_cot_errors.log            错误日志
"""

import argparse
import json
import re
import sys
import os # 新增 os 模块
import time
import traceback
import logging     # 日志模块
import concurrent.futures # 新增：用于多线程并发请求
import backoff     # 指数退避重试装饰器（应对偶发的 5xx/429）
from pathlib import Path

# ===========================================================================
# 路径配置与模块导入
# ===========================================================================
# 定位项目根目录和 src/radar/ 包路径
_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root / "src" / "radar"))
parent_dir = _project_root

from openai import (
    OpenAI,
    RateLimitError,
    APIError,
    APIConnectionError,
    APITimeoutError,
)
import debate_config as config
import debate_metrics as metrics_utils        # 共享的指标计算 / 输出工具
from log_config import setup_logging

logger = logging.getLogger(__name__)

# 方法名称，用于命名输出文件夹和索引文件
METHOD_NAME = "CoT"

# 将基础输出目录统一设为 results/baselines，保持整个项目的输出整洁一致
BASE_RESULTS_DIR = parent_dir / "results" / "baselines"
RESULTS_DIR = BASE_RESULTS_DIR / METHOD_NAME

# 修复：加上 BASE_RESULTS_DIR 前缀，让索引和日志也存到统一目录下
INDEX_PATH = BASE_RESULTS_DIR / "baseline_cot_index.jsonl"
ERRORS_PATH = BASE_RESULTS_DIR / "baseline_cot_errors.log"

# ---------------------------------------------------------------------------
# 提示设计 —— 结合 Taxonomy 分类边界与 Self-Ask 问题分解的 CoT
# ---------------------------------------------------------------------------
COT_SYSTEM_PROMPT = (
    "You are a professional fact-checker. Your job is to determine whether a news claim "
    "is REAL or FAKE. Reason step by step using your own knowledge, then "
    "give a final verdict.\n\n"
    "Definitions for classification:\n"
    "- REAL: The claim is factually accurate, supported by evidence, and presented in the correct context.\n"
    "- FAKE: The claim is fabricated, contains manipulated content, takes facts wildly out of context to mislead, or makes definitively false assertions.\n\n"
    "CRUCIAL RULE AGAINST BIAS:\n"
    "Do NOT classify a claim as FAKE simply because you lack the specific internal knowledge to verify every minor detail. "
    "Absence of evidence is not evidence of absence. You must only classify a claim as FAKE if you recall specific, reliable facts that explicitly CONTRADICT the claim.\n\n"
    "Output protocol -- structure your response in exactly this format:\n"
    "Reasoning: <your step-by-step deconstruction and verification, 3-6 sentences>\n"
    "Verdict: <REAL or FAKE>\n\n"
    "The Verdict line must be the LAST line, and must contain only the "
    "single word REAL or FAKE."
)

COT_USER_PROMPT_TEMPLATE = (
    "Claim: \"\"\"{news}\"\"\"\n\n"
    "Let's verify this claim systematically:\n"
    "1. Deconstruct: Break down the claim into verifiable sub-questions (e.g., Did entity X exist? Did event Y happen on date Z?).\n"
    "2. Fact-Check: Answer each sub-question based on your internal knowledge. If a key fact is unverifiable or strongly conflicts with known facts, note it.\n"
    "3. Synthesize: Assess whether the core assertion holds true based on the sub-answers.\n\n"
    "Now, provide your reasoning and final verdict."
)

# 使用配置模块提供的 API 密钥和基础 URL 初始化 OpenAI 客户端
_client = OpenAI(api_key=config.ACTIVE_API_KEY, base_url=config.ACTIVE_API_BASE)


def _provider_extra() -> dict:
    """
    根据 LLM 提供商返回需要附加的额外请求参数。
    目前只为 DeepSeek 模型添加 thinking 控制参数，
    以保持与同一项目下其他管线的参数一致性。
    """
    if config.LLM_PROVIDER == "deepseek":
        return {"extra_body": {"thinking": {
            "type": "enabled" if config.DEEPSEEK_THINKING_ENABLED else "disabled"
        }}}
    return {}


# ---------------------------------------------------------------------------
# 带 backoff 重试的 LLM 调用包装
# ---------------------------------------------------------------------------
@backoff.on_exception(
    backoff.expo,
    (RateLimitError, APIError, APIConnectionError, APITimeoutError),
    max_tries=8,
    jitter=backoff.full_jitter,
)
def _call_with_retry(**kwargs):
    """对 _client.chat.completions.create 的薄封装，附带退避重试。"""
    return _client.chat.completions.create(**kwargs)


def parse_verdict(raw: str) -> tuple[str, str]:
    """
    从 CoT 响应中提取推理文本和最终判决。

    提取策略（双重后备）：
      1. 首先尝试在文本中寻找显式的 "Verdict:" 行，并提取其后的 REAL/FAKE。
      2. 若找不到，则回退到在全部文本中查找最后一次出现的 REAL 或 FAKE。

    参数:
        raw (str): 模型返回的原始文本

    返回:
        tuple[str, str]: (reasoning_text, verdict)
            其中 verdict 为 "REAL"、"FAKE" 或 "UNCERTAIN"
    """
    if not raw:
        return "", "UNCERTAIN"
    raw = raw.strip()

    # 策略 1：匹配以 “Verdict:” 开头并紧接 REAL 或 FAKE 的行（不区分大小写）
    m = re.search(
        r"(?im)^\s*verdict\s*[:：]\s*\**\s*(REAL|FAKE)\b",
        raw,
    )
    if m:
        verdict = m.group(1).upper()
        # 推理内容 = 截取该行之前的所有文本
        reasoning = raw[:m.start()].strip()
        # 如果模型在开头也写了 “Reasoning:” 前缀，将其去除，使输出更干净
        reasoning = re.sub(r"(?im)^\s*reasoning\s*[:：]\s*", "", reasoning).strip()
        return reasoning, verdict

    # 策略 2：在全文搜索所有 REAL 或 FAKE 的单词，取最后一个匹配作为判决
    finds = list(re.finditer(r"\b(REAL|FAKE)\b", raw, flags=re.IGNORECASE))
    if finds:
        return raw, finds[-1].group(1).upper()

    # 如果上述两策略均未匹配，返回 UNCERTAIN（未知标签）
    return raw, "UNCERTAIN"


# ---------------------------------------------------------------------------
# 单条样本处理函数
# ---------------------------------------------------------------------------
def per_sample_path(sample_id: str) -> Path:
    """
    根据样本 ID 生成安全的文件路径（避免目录遍历问题）。
    把斜杠和反斜杠替换为下划线。
    """
    safe_id = sample_id.replace("/", "_").replace("\\", "_")
    return RESULTS_DIR / f"{safe_id}.json"


def run_one(record: dict) -> dict:
    """
    处理单条新闻声明：
      1. 检查是否已有缓存文件（断点续跑支持）
      2. 构建用户提示并调用 LLM
      3. 解析推理内容和判决
      4. 保存详细的样本 JSON，返回用于索引的摘要信息

    参数:
        record: 包含 id, text, gold_label 等字段的字典

    返回:
        dict: 含 id, method, gold, pred, skipped 的字典
    """
    sample_id = record["id"]
    out_path = per_sample_path(sample_id)

    # 断点续跑：如果结果文件已存在，直接读取并标记为跳过
    # （在并发模式下，各个线程会独立检查自己的文件是否存在，互不干扰）
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            return {
                "id": sample_id, "method": METHOD_NAME,
                "gold": record["gold_label"], "pred": existing.get("verdict"),
                "skipped": True,
            }
        except Exception:
            # 文件损坏则继续执行 API 调用
            pass

    # 构建用户输入，将新闻文本填入模板
    user_prompt = COT_USER_PROMPT_TEMPLATE.format(news=record["text"])
    kwargs = dict(
        model=config.ACTIVE_MODEL,
        messages=[
            {"role": "system", "content": COT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,  # 零温度确保确定性输出，适合基准测试
        max_tokens=2048,  # 为多句推理留出充足空间
    )
    # 合并提供商特定参数（如 DeepSeek 的 thinking 开关）
    kwargs.update(_provider_extra())
    # 用 _call_with_retry 替代直调：偶发限流 / 网络抖动会自动指数退避重试
    resp = _call_with_retry(**kwargs)
    raw = resp.choices[0].message.content or ""
    reasoning, verdict = parse_verdict(raw)

    # 组装详细的输出载荷
    payload = {
        "id": sample_id,
        "news_text": record["text"],
        "gold_label": record["gold_label"],
        "raw_label": record["raw_label"],
        "platform": record["platform"],
        "publish_time": record["publish_time"],
        "method": METHOD_NAME,
        "verdict": verdict,
        "reasoning": reasoning,  # 保存提取出的推理文本
        "raw_response": raw,  # 保留原始响应，便于事后审查
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
        },
    }
    # 写入文件。因为每个样本的 id 不同，out_path 也是独占的，所以在多线程下写入也是线程安全的。
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # 返回给批量循环的摘要信息
    return {
        "id": sample_id, "method": METHOD_NAME,
        "gold": record["gold_label"], "pred": verdict,
        "skipped": False,
    }


# ---------------------------------------------------------------------------
# 批量处理主循环 (并发优化版 + 详细评估指标计算与持久化保存)
# ---------------------------------------------------------------------------
def main():
    """
    主函数：
    1. 解析命令行参数
    2. 读取输入JSONL文件
    3. 并发处理样本（支持缓存续跑）
    4. 输出索引文件和错误日志
    5. 计算 Accuracy, Precision, Recall, F1 等详细评估指标
    6. 将评估指标保存为独立的 JSON 文件
    """
    setup_logging()

    ap = argparse.ArgumentParser(description=f"Baseline {METHOD_NAME} runner (Concurrent).")
    ap.add_argument("--in", dest="inp", required=True,
                    help="输入 JSONL 文件路径")
    ap.add_argument("--limit", type=int, default=None,
                    help="限制处理的样本数量（小规模快速测试）")
    ap.add_argument("--start", type=int, default=0,
                    help="从第 N 条开始处理（用于断点续跑）")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="（已弃用，保留以保证向后兼容）—— 限流防护已由 backoff 接管")
    ap.add_argument("--workers", type=int, default=8,
                    help="并发线程数（默认：8。如遇API限流，可适当调低）")
    args = ap.parse_args()

    inp = Path(args.inp)
    if not inp.exists():
        sys.exit(f"[FAIL] Input not found: {inp}")

    # 读取全部记录，过滤空行
    print(f"[Step 1/4] Loading dataset...")
    records = [json.loads(l) for l in inp.read_text(encoding="utf-8").splitlines()
               if l.strip()]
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
    t_start = time.time()

    print(f"[Step 3/4] Running {METHOD_NAME} on {len(records)} samples...")

    # 索引和错误日志均以追加模式打开，便于多次运行累积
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

                    idx.write(json.dumps(s, ensure_ascii=False) + "\n")
                    idx.flush()

                    tag = "(cached)" if s["skipped"] else ""
                    ok = "[OK]" if pred == gold else "[MISMATCH]"
                    print(
                        f"[{i}/{len(records)}] {sid} gold={gold} -> pred={pred} "
                        f"{ok} {tag}")
                    # 已删除显式 sleep —— 限流防护改由 _call_with_retry 的 backoff 接管

                except Exception as e:
                    n_errors += 1
                    err.write(f"[{sid}] {type(e).__name__}: {e}\n"
                              f"{traceback.format_exc()}\n---\n")
                    err.flush()
                    logger.error(f"[{i}/{len(records)}] FAILED {sid} ({type(e).__name__}: {e})")

    # ---------- 计算并保存最终评估指标（统一 schema）----------
    print(f"[Step 4/4] Saving metrics...")
    elapsed = time.time() - t_start
    metrics_path = BASE_RESULTS_DIR / f"baseline_{METHOD_NAME.lower()}_metrics.json"
    metrics_utils.write_metrics_json(
        out_path=metrics_path,
        method=METHOD_NAME,
        full_name="Chain-of-Thought baseline",
        counter=counter,
        n_skipped=n_skipped,
        n_errors=n_errors,
        time_elapsed_seconds=elapsed,
        config_module=config,
    )

    # ---------- 终端漂亮打印 ----------
    metrics_utils.print_summary(METHOD_NAME, counter, n_skipped, n_errors, elapsed)
    print(f"[SAVED] Metrics successfully saved to: {metrics_path}\n")


if __name__ == "__main__":
    main()