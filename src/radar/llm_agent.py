"""
LLM 智能体封装模块（Agent）。

提供单个 LLM 智能体的抽象，封装了：
  - 基于 OpenAI 兼容接口的对话请求（支持 DeepSeek / OpenAI 等提供商）
  - 指数退避重试机制（应对 RateLimitError / 网络抖动）
  - 共享记忆压缩（当辩论历史超过阈值时自动摘要，避免上下文溢出）
  - 提供商感知的额外参数注入（如 DeepSeek 的 thinking 模式开关）

被 debate_engine.py 中的 Debate 类调用，每个辩论角色（正方、反方、法官）各持有一个 Agent 实例。
"""

import time
import logging
import backoff

logger = logging.getLogger(__name__)

from openai import (
    OpenAI,
    RateLimitError,
    APIError,
    APIConnectionError,
    APITimeoutError,
)

from debate_config import (
    ACTIVE_API_KEY,
    ACTIVE_API_BASE,
    LLM_PROVIDER,
    DEEPSEEK_THINKING_ENABLED,
    SUPPORT_MODELS,
    MAX_COMPLETION_TOKENS,
    MEMORY_SUMMARIZE_THRESHOLD,
    MEMORY_KEEP_RECENT,
    SHARED_MEMORY_PROMPT,
)
from token_utils import num_tokens_from_string, model2max_context

# ---------------------------------------------------------------------------
# Shared OpenAI-compatible client
# ---------------------------------------------------------------------------
# DeepSeek's API is OpenAI-compatible at the chat-completions level, so we use
# the official `openai` SDK (>=1.0) and just point the base_url at DeepSeek.
# A single shared client is fine -- the SDK is thread-safe and reuses HTTP
# connections, which is exactly what we want when running 14+ agents.
_client = OpenAI(api_key=ACTIVE_API_KEY, base_url=ACTIVE_API_BASE)


class Agent:
    """Single LLM agent.

    Wraps a chat-completion call with:
    - retry/backoff on transient errors
    - shared-memory compression for long debates
    - provider-aware extra body (e.g. DeepSeek thinking flag)
    """

    def __init__(self, model_name: str, name: str,
                 temperature: float, sleep_time: float = 0) -> None:
        """
        参数:
            model_name: LLM 模型标识符（如 "deepseek-chat", "gpt-4o"）。
            name: 智能体名称（如 "Affirmative_Opening", "Judge_Accuracy"）。
            temperature: 默认生成温度，控制回复的随机性。
            sleep_time: 每次请求前的休眠秒数（用于 API 速率限制）。
        """
        self.model_name = model_name
        self.name = name
        self.temperature = temperature
        self.sleep_time = sleep_time
        self.system_prompt = ""

    # ------------------------------------------------------------------ 工具方法
    def _validate_model(self):
        """校验模型名称是否在支持列表中，不在则抛出 ValueError。"""
        if self.model_name not in SUPPORT_MODELS:
            raise ValueError(f"Model {self.model_name} not in {SUPPORT_MODELS}")

    def _limit_tokens(self, max_tokens: int) -> int:
        """将 max_tokens 限制在 [1, MAX_COMPLETION_TOKENS] 范围内。"""
        return max(1, min(max_tokens, MAX_COMPLETION_TOKENS))

    def _provider_extra_kwargs(self) -> dict:
        """Build provider-specific extra request kwargs.

        For DeepSeek V4 we explicitly set the `thinking` field to keep
        non-thinking-mode (faster, cheaper, direct answers).
        """
        if LLM_PROVIDER == "deepseek":
            thinking_type = "enabled" if DEEPSEEK_THINKING_ENABLED else "disabled"
            return {"extra_body": {"thinking": {"type": thinking_type}}}
        return {}

    # ------------------------------------------------------------------ 核心请求
    def _make_request(self, messages: list, max_tokens: int,
                      temperature: float) -> str:
        """发送一次聊天补全请求，返回助手的文本回复。"""
        kwargs = dict(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        kwargs.update(self._provider_extra_kwargs())

        resp = _client.chat.completions.create(**kwargs)
        try:
            return resp.choices[0].message.content
        except (AttributeError, IndexError) as e:
            raise ValueError(f"API returned unexpected response format: {e}")

    @backoff.on_exception(
        backoff.expo,
        (RateLimitError, APIError, APIConnectionError, APITimeoutError),
        max_tries=20,
    )
    def query(self, messages: list, max_tokens: int, temperature: float) -> str:
        """带指数退避重试的 LLM 查询入口。最多重试 20 次。"""
        time.sleep(self.sleep_time)
        self._validate_model()
        limited_tokens = self._limit_tokens(max_tokens)
        return self._make_request(messages, limited_tokens, temperature)

    def set_meta_prompt(self, prompt: str):
        """设置该 Agent 的系统提示词（角色描述、行为准则等）。"""
        self.system_prompt = prompt

    # -------------------------------------------------------------- 记忆压缩
    def summarize_memory(self, memory: list) -> str:
        """对辩论历史进行摘要压缩。

        使用论文附录 B 中的 Shared Memory 提示词，确保压缩后的上下文
        保留：主要声明、支持论据、反驳意见和未解决的矛盾点。
        """
        summarizer_prompt = [
            {"role": "system", "content": SHARED_MEMORY_PROMPT},
            *memory,
            {"role": "user", "content": "Please provide the summary now."},
        ]
        try:
            return self._make_request(summarizer_prompt, 256, 0.3)
        except Exception as e:
            logger.warning("Summarization failed: %s", e)
            return "[Summary unavailable]"

    def _prepare_memory_context(self, shared_memory: list) -> list:
        """当共享记忆超过阈值时自动压缩：摘要旧记忆 + 保留最近几轮完整对话。"""
        if len(shared_memory) <= MEMORY_SUMMARIZE_THRESHOLD:
            return shared_memory

        recent = shared_memory[-MEMORY_KEEP_RECENT:]
        summary = self.summarize_memory(shared_memory[:-MEMORY_KEEP_RECENT])
        return [{"role": "system", "content": f"[Debate Summary]: {summary}"}] + recent

    def _calculate_max_tokens(self, messages: list) -> int:
        """根据已用上下文 token 数和模型最大窗口，计算本次请求可用的 max_tokens。"""
        ctx_tokens = sum(num_tokens_from_string(m["content"], self.model_name)
                         for m in messages)
        max_context = model2max_context.get(self.model_name, 128_000)
        available_tokens = max_context - ctx_tokens
        return max(64, min(available_tokens, MAX_COMPLETION_TOKENS))

    # --------------------------------------------------------------- 公开接口
    def ask(self, shared_memory: list, prompt: str, temperature: float = None):
        """对外主接口：组装系统提示 + 共享记忆 + 用户输入，发送请求并返回回复。

        消息组装顺序：system_prompt → 压缩后的 shared_memory → 用户输入。
        用户输入前缀为智能体名称（如 "Affirmative_Opening: ..."），
        以便在共享记忆压缩时识别发言者身份。

        参数:
            shared_memory: 完整的共享对话历史（list of dict）。
            prompt: 本轮用户输入内容。
            temperature: 覆盖默认温度；为 None 时使用 self.temperature。

        返回:
            str: LLM 生成的文本回复。
        """
        memory_ctx = self._prepare_memory_context(shared_memory)

        # 智能体名称前缀用于共享记忆压缩时识别发言者
        messages = (
            [{"role": "system", "content": self.system_prompt}]
            + memory_ctx
            + [{"role": "user", "content": f"{self.name}: {prompt}"}]
        )

        max_tokens = self._calculate_max_tokens(messages)
        effective_temperature = temperature if temperature is not None else self.temperature

        return self.query(messages, max_tokens, effective_temperature)


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------
def build_agent(cfg, model_name: str, T: float, sleep: float):
    """根据 RoleConfig 创建并返回一个配置好系统提示词的 Agent 实例。"""
    agent = Agent(model_name, cfg.name, T, sleep)
    agent.set_meta_prompt(cfg.meta_prompt)
    return agent
