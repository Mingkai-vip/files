"""
RADAR end-to-end smoke test against the real DeepSeek API + Tavily.

Run from the project root:
    python scripts/run_radar_sample.py

What it does:
    1. Prints the active configuration (so you can see at a glance which
       version of the pipeline you are running).
    2. Pre-flight checks: DeepSeek + Tavily reachability.
    3. Runs the full Debate.run() pipeline on one Apple-quantum-computer claim.
    4. Prints a post-run summary of what actually happened (evidence sources,
       reformulation outcomes, verdict).

Expected runtime: ~60-180 seconds (~36 LLM calls + a few HTTP retrievals).
Expected cost on deepseek-v4-flash + Tavily basic: < $0.03 per sample.
"""

import sys
import time
import json
from pathlib import Path

# 防御性路径挂载：确保能正确导入 src/radar/ 包下的核心模块
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src" / "radar"))

from openai import OpenAI
import debate_config as config
import logging
from log_config import setup_logging

logger = logging.getLogger(__name__)


# ============================================================================
# Pretty banner helpers
# ============================================================================
def banner(title: str, *, char: str = "=", width: int = 60):
    """在控制台打印带装饰线的标题。"""
    print(char * width)
    print(title)
    print(char * width)


def print_config_summary():
    """打印当前 RADAR 配置摘要（提供商、模型、证据系统、自适应检索等）。"""
    banner("RADAR Configuration")
    print(f"  Provider:           {config.LLM_PROVIDER}")
    print(f"  Model:              {config.ACTIVE_MODEL}")
    print(f"  Base URL:           {config.ACTIVE_API_BASE}")
    print(f"  Thinking:           "
          f"{'enabled' if config.DEEPSEEK_THINKING_ENABLED else 'DISABLED'}")
    print(f"  ---------------- Evidence ----------------")
    print(f"  Wikipedia:          enabled")
    if config.ENABLE_TAVILY:
        print(f"  Tavily:             enabled "
              f"(depth={config.TAVILY_SEARCH_DEPTH}, "
              f"top_k={config.TAVILY_MAX_RESULTS}, "
              f"initial={config.TAVILY_IN_INITIAL}, "
              f"adaptive={config.TAVILY_IN_ADAPTIVE})")
    else:
        print(f"  Tavily:             DISABLED")
    print(f"  Adaptive retrieval: "
          f"{'enabled' if config.ADAPTIVE_RETRIEVAL else 'DISABLED'} "
          f"(max_reformulations={config.ADAPTIVE_RETRIEVAL_MAX_REFORMULATIONS}/side)")
    print()


# ============================================================================
# Pre-flight: verify each external dependency BEFORE running the pipeline
# ============================================================================
def preflight_deepseek():
    """DeepSeek API 连通性预检：发送一条简单请求验证 API 密钥和网络。"""
    banner("Pre-flight 1/2: DeepSeek API ping")
    client = OpenAI(api_key=config.ACTIVE_API_KEY, base_url=config.ACTIVE_API_BASE)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=config.ACTIVE_MODEL,
        messages=[{"role": "user", "content": "Say hello in exactly 5 words."}],
        temperature=0.0,
        max_tokens=50,
        extra_body={
            "thinking": {
                "type": "enabled" if config.DEEPSEEK_THINKING_ENABLED else "disabled"
            }
        },
    )
    dt = time.time() - t0
    print(f"  reply:    {resp.choices[0].message.content!r}")
    print(f"  tokens:   prompt={resp.usage.prompt_tokens}, "
          f"completion={resp.usage.completion_tokens}")
    print(f"  latency:  {dt:.2f}s")
    print(f"  [OK] DeepSeek OK\n")


def preflight_tavily():
    """Tavily API 连通性预检：验证 SDK 安装和 API 密钥有效性。

    返回:
        bool: True 表示 Tavily 可用，False 表示不可用（但仍可继续运行）。
    """
    banner("Pre-flight 2/2: Tavily API ping")
    if not config.ENABLE_TAVILY:
        print("  Tavily disabled in config -- skipping.\n")
        return False

    # 1. Is the SDK installed?
    try:
        from tavily import TavilyClient
    except ImportError:
        logger.warning("tavily-python NOT INSTALLED. Run: pip install tavily-python")
        print("  [FAIL] tavily-python NOT INSTALLED.")
        print("     Run:  pip install tavily-python")
        print("     The pipeline will continue but Tavily will be silently disabled.\n")
        return False

    # 2. Does the key work?
    try:
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        t0 = time.time()
        resp = client.search(
            query="apple quantum computer", max_results=2,
            search_depth=config.TAVILY_SEARCH_DEPTH,
        )
        dt = time.time() - t0
        results = resp.get("results", []) if isinstance(resp, dict) else []
        print(f"  results:  {len(results)} hits in {dt:.2f}s")
        for r in results[:2]:
            print(f"            - {r.get('title','')[:55]}  ({r.get('url','')[:50]})")
        print(f"  [OK] Tavily OK\n")
        return True
    except Exception as e:
        logger.error("Tavily call failed: %s: %s", type(e).__name__, e)
        print(f"  [FAIL] Tavily call failed: {type(e).__name__}: {e}")
        print("     The pipeline will continue but Tavily will be silently disabled.\n")
        return False


# ============================================================================
# Main pipeline run
# ============================================================================
def run_full_debate():
    """执行一次完整的 RADAR 辩论流程（单样本端到端测试）。

    使用硬编码的示例新闻运行 Debate.run()，然后打印
    证据池摘要、自适应检索日志和总耗时。
    """
    banner("Full RADAR debate on one sample")
    news_text = "Apple will release a new quantum computer next year."
    news_path = Path("apple_quantum.txt")

    from debate_engine import Debate

    t0 = time.time()
    debate = Debate(model_name=config.ACTIVE_MODEL, T=0.7, sleep=0.5)
    debate.run(news_text=news_text, news_path=news_path)
    dt = time.time() - t0

    print()
    banner("Post-run Summary", char="-")

    # Evidence pool by source
    if debate.evidence_data:
        ev = debate.evidence_data.get("evidence", {})
        by_source = {}
        for v in ev.values():
            by_source[v.get("source", "?")] = by_source.get(v.get("source", "?"), 0) + 1
        print(f"  Evidence pool: {len(ev)} total entries")
        for s, n in by_source.items():
            print(f"    - {s}: {n}")

    # Adaptive retrieval outcomes
    if hasattr(debate, "_reformulation_log") and debate._reformulation_log:
        print(f"  Adaptive retrieval log:")
        for entry in debate._reformulation_log:
            action = entry.get("action", "?")
            speaker = entry.get("speaker", "?")
            query = entry.get("query", "")
            extra = ""
            if action == "rewrite_hit":
                extra = (f" -> {entry.get('n_hits',0)} hits "
                         f"(sources={entry.get('sources',[])})")
            print(f"    [{action}] {speaker}: {query!r}{extra}")
    print(f"\n  Total runtime: {dt:.1f}s")


# ============================================================================
# Entrypoint
# ============================================================================
if __name__ == "__main__":
    setup_logging()
    print()
    print("[Step 1/5] Configuration")
    print_config_summary()

    # Pre-flight checks
    print("[Step 2/5] DeepSeek pre-flight check")
    try:
        preflight_deepseek()
    except Exception as e:
        logger.error("DeepSeek pre-flight failed: %s: %s", type(e).__name__, e)
        print(f"[FAIL] DeepSeek pre-flight failed: {type(e).__name__}: {e}")
        sys.exit(1)

    print("[Step 3/5] Tavily pre-flight check")
    tavily_ok = preflight_tavily()

    # Full pipeline run
    print("[Step 4/5] Running full debate")
    try:
        run_full_debate()
    except Exception as e:
        logger.error("Pipeline FAILED: %s: %s", type(e).__name__, e)
        print(f"[FAIL] Pipeline FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print()
    print("[Step 5/5] Done")
    if tavily_ok:
        print("[OK] All checks passed (DeepSeek + Tavily both active).")
    else:
        print("[WARN] Pipeline completed but Tavily was NOT active. "
              "Verify your installation and re-run.")