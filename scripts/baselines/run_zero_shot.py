"""
Baseline 1/3: Zero-Shot (ZS).
零样本基线方法：直接询问LLM "这条声明是真实的(REAL)还是虚假的(FAKE)?"，
不提供推理提示、不引入外部证据、不使用多轮迭代优化。
这是最简化的基线方法——反映LLM在没有任何上下文辅助时的"原始知识"。

使用方法（从项目根目录运行）:
    python scripts/baselines/run_zero_shot.py --in data/mcfend_test.jsonl --limit 6      # 小规模测试
    python scripts/baselines/run_zero_shot.py --in data/mcfend_test.jsonl                # 完整运行
    python scripts/baselines/run_zero_shot.py --in data/mcfend_test.jsonl --workers 10   # 指定10个并发线程运行

输出:
    results/baselines/ZS/<news_id>.json                每条样本的详细结果
    results/baselines/baseline_zs_index.jsonl          运行过程中的汇总索引(append模式)
    results/baselines/baseline_zs_errors.log           运行失败的错误日志
"""

import argparse    # 命令行参数解析
import json        # JSON格式读写
import re          # 正则表达式，用于从模型回复中提取判决词
import sys         # 系统功能，如退出程序
import os          # 新增：用于路径处理
import time        # 时间控制，速率限制/计算耗时
import traceback   # 详细的异常堆栈跟踪
import logging     # 日志模块
import concurrent.futures # 新增：用于多线程并发请求
import backoff     # 指数退避重试装饰器（应对偶发的 5xx/429）
from pathlib import Path   # 面向对象的文件系统路径操作

# ---------------------------------------------------------------------------
# 路径配置与模块导入
# ---------------------------------------------------------------------------
# 定位项目根目录和 src/radar/ 包路径，确保从任意工作目录启动都能正确导入
_project_root = Path(__file__).resolve().parent.parent.parent   # scripts/baselines/ → 项目根
sys.path.insert(0, str(_project_root / "src" / "radar"))
parent_dir = _project_root  # 保留 parent_dir 变量以兼容后续路径计算

from openai import (
    OpenAI,
    RateLimitError,
    APIError,
    APIConnectionError,
    APITimeoutError,
)
import debate_config as config               # 项目配置模块，存放API密钥、模型名等
import debate_metrics as metrics_utils        # 共享的指标计算 / 输出工具
from log_config import setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量定义：方法名称、输出目录、索引文件和错误日志路径
# ---------------------------------------------------------------------------
METHOD_NAME = "ZS"                                         # 当前方法标识

# 将基础输出目录统一设为 results/baselines，保持整个项目的输出整洁一致
BASE_RESULTS_DIR = parent_dir / "results" / "baselines"
RESULTS_DIR = BASE_RESULTS_DIR / METHOD_NAME               # 单样本结果存储目录
INDEX_PATH = BASE_RESULTS_DIR / "baseline_zs_index.jsonl"  # 汇总索引文件(追加写入)
ERRORS_PATH = BASE_RESULTS_DIR / "baseline_zs_errors.log"  # 错误日志文件(追加写入)


# ---------------------------------------------------------------------------
# 提示词设计 —— 引入 Taxonomy (分类边界) 优化的 Zero-Shot
# ---------------------------------------------------------------------------
ZS_SYSTEM_PROMPT = (
    "You are a professional fact-checker. Your job is to classify a news claim as either "
    "REAL or FAKE based on your own knowledge. Do not use external tools, "
    "do not provide reasoning, just give the verdict.\n\n"
    "Definitions for classification:\n"
    "- REAL: The claim is factually accurate, supported by evidence, and presented in the correct context.\n"
    "- FAKE: The claim is fabricated, contains manipulated content, takes facts wildly out of context to mislead, or makes definitively false assertions.\n\n"
    "Output protocol -- output ONLY one word, either REAL or FAKE. "
    "Nothing else."
)

ZS_USER_PROMPT_TEMPLATE = "Claim: \"\"\"{news}\"\"\"\n\nVerdict:"


# ---------------------------------------------------------------------------
# OpenAI兼容的客户端实例（全局单例，避免重复初始化开销）
# 基于config模块中的配置连接到DeepSeek或其他兼容服务
# ---------------------------------------------------------------------------
_client = OpenAI(api_key=config.ACTIVE_API_KEY, base_url=config.ACTIVE_API_BASE)


def _provider_extra() -> dict:
    """
    根据LLM提供商返回额外参数。
    当前仅针对DeepSeek模型: 根据config中的开关决定是否启用"thinking"模式。
    这保持了与RADAR流程的参数一致性。

    返回:
        dict: 传递给API调用的额外参数字典，如果不需要额外参数则返回空字典。
    """
    if config.LLM_PROVIDER == "deepseek":
        # 根据配置决定是否启用思考链
        return {"extra_body": {"thinking": {"type": "disabled"}}}
    return {}


# ---------------------------------------------------------------------------
# 带 backoff 重试的 LLM 调用包装
# ---------------------------------------------------------------------------
# 对 RateLimitError / APIError / 网络层错误做指数退避，最多 8 次。
# 这是删除显式 sleep 限流后的安全网：偶发 429 不会让样本直接失败，
# 而是被 backoff 自动重试。
@backoff.on_exception(
    backoff.expo,
    (RateLimitError, APIError, APIConnectionError, APITimeoutError),
    max_tries=8,
    jitter=backoff.full_jitter,
)
def _call_with_retry(**kwargs):
    """对 _client.chat.completions.create 的薄封装，附带退避重试。"""
    return _client.chat.completions.create(**kwargs)


def parse_verdict(raw: str) -> str:
    """
    将模型的原始输出强制转换为 REAL / FAKE / UNCERTAIN 三类标签之一。

    模型被要求只输出一个词，但实际输出可能包含标点、前言、解释等额外内容，
    因此需要防御性的模式匹配。

    参数:
        raw: 模型回复的原始文本字符串

    返回:
        str: 归一化后的标签，"REAL", "FAKE", 或 "UNCERTAIN"
    """
    # 空输入处理
    if not raw:
        return "UNCERTAIN"

    # 统一转为大写并去除首尾空白
    t = raw.strip().upper()

    # 查找所有匹配项
    finds = list(re.finditer(r"\b(REAL|FAKE)\b", t))
    if finds:
        # 取最后一次出现的匹配结果
        return finds[-1].group(1)

    # 若均未匹配，返回不确定标签
    return "UNCERTAIN"


# ---------------------------------------------------------------------------
# 每条样本的结果文件路径生成函数
# ---------------------------------------------------------------------------
def per_sample_path(sample_id: str) -> Path:
    """
    根据样本ID生成安全且唯一的文件系统路径。
    将路径分隔符替换为下划线，防止路径穿越问题。

    参数:
        sample_id: 样本的唯一标识符

    返回:
        Path: 该样本结果应存储的完整路径
    """
    safe_id = sample_id.replace("/", "_").replace("\\", "_")
    return RESULTS_DIR / f"{safe_id}.json"


def run_one(record: dict) -> dict:
    """
    处理单条样本的核心函数：
    1. 检查缓存（断点续跑支持）
    2. 调用LLM获取判决
    3. 解析输出并保存详细结果

    参数:
        record: 包含 id, text, gold_label 等字段的字典

    返回:
        dict: 包含 id, method, gold, pred, skipped 的汇总信息
    """
    sample_id = record["id"]
    out_path = per_sample_path(sample_id)

    # ---------- 断点续跑：如果结果文件已存在，直接读取并标记为跳过 ----------
    # （在并发模式下，各个线程会独立检查自己的文件是否存在，互不干扰）
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            return {
                "id": sample_id,
                "method": METHOD_NAME,
                "gold": record["gold_label"],
                "pred": existing.get("verdict"),
                "skipped": True,   # 标记为已缓存，跳过API调用
            }
        except Exception:
            # 如果文件损坏，则继续执行API调用
            pass

    # ---------- 构建用户提示 ----------
    user_prompt = ZS_USER_PROMPT_TEMPLATE.format(news=record["text"])

    # ---------- API调用参数 ----------
    kwargs = dict(
        model=config.ACTIVE_MODEL,
        messages=[
            {"role": "system", "content": ZS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,   # 零温度确保确定性输出，适合分类任务
        max_tokens=20,     # 只需要一个词，token数极少
    )
    # 合并提供商特有的额外参数（如DeepSeek的thinking开关）
    kwargs.update(_provider_extra())

    # ---------- 执行API调用 ----------
    # 用 _call_with_retry 替代直调：偶发的限流 / 网络抖动会自动指数退避重试
    resp = _call_with_retry(**kwargs)
    raw = resp.choices[0].message.content or ""

    # 解析模型输出
    verdict = parse_verdict(raw)

    # ---------- 构建详细的输出载荷 ----------
    payload = {
        "id": sample_id,
        "news_text": record["text"],
        "gold_label": record["gold_label"],
        "raw_label": record["raw_label"],
        "platform": record["platform"],
        "publish_time": record["publish_time"],
        "method": METHOD_NAME,
        "verdict": verdict,
        "raw_response": raw,       # 保留原始输出用于调试
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
        },
    }
    # 写入单样本结果文件（JSON格式，缩进美化）
    # 因为每个样本的 id 不同，out_path 也是独占的，所以在多线程下写入也是线程安全的。
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # 返回索引行所需信息
    return {
        "id": sample_id,
        "method": METHOD_NAME,
        "gold": record["gold_label"],
        "pred": verdict,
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

    # ---------- 命令行参数定义 ----------
    ap = argparse.ArgumentParser(description=f"Baseline {METHOD_NAME} runner (Concurrent).")
    ap.add_argument("--in", dest="inp", required=True,
                    help="输入的JSONL文件路径")
    ap.add_argument("--limit", type=int, default=None,
                    help="限制处理的样本数量(用于小规模测试)")
    ap.add_argument("--start", type=int, default=0,
                    help="从第几条记录开始处理(用于断点续跑)")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="（已弃用，保留以保证向后兼容）—— 限流防护已由 backoff 接管")
    ap.add_argument("--workers", type=int, default=8,
                    help="并发线程数(默认: 8。如遇API限流，可适当调低)")
    args = ap.parse_args()

    # ---------- 输入验证与目录准备 ----------
    inp = Path(args.inp)
    if not inp.exists():
        sys.exit(f"[FAIL] Input not found: {inp}")

    # ---------- 读取JSONL数据 ----------
    print(f"[Step 1/4] Loading dataset...")
    records = [json.loads(l) for l in inp.read_text(encoding="utf-8").splitlines()
               if l.strip()]
    if args.start:
        records = records[args.start:]
    if args.limit:
        records = records[:args.limit]

    # ---------- 输入验证与目录准备 ----------
    print(f"[Step 2/4] Preparing output directories...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 统计计数器初始化 ----------
    # 用 metrics_utils.ConfusionCounter 与 RADAR 端共享同一口径
    counter = metrics_utils.ConfusionCounter()
    n_skipped = n_errors = 0
    t_start = time.time()

    print(f"[Step 3/4] Running {METHOD_NAME} on {len(records)} samples...")

    # 以追加模式打开索引文件和错误日志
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

                    # 构建并打印控制台信息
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
        full_name="Zero-Shot baseline",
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