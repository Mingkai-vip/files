"""
Token 计数与模型上下文窗口工具模块。

提供以下功能：
  - model2max_context: 各模型最大上下文窗口的映射表（用于计算剩余可用 token）
  - num_tokens_from_string(): 基于 tiktoken 的 token 计数函数
  - OutOfQuotaException / AccessTerminatedException: API 配额相关的自定义异常

被 llm_agent.py 中的 Agent 类调用，用于在发送请求前估算上下文长度并动态调整 max_tokens。
注：DeepSeek 未公开 tiktoken 编码，回退使用 cl100k_base 进行近似计算。
"""

import tiktoken

# ---------------------------------------------------------------------------
# 各模型最大上下文窗口（token 数）
# 用于 Agent._calculate_max_tokens() 中计算剩余可用 token 空间
# ---------------------------------------------------------------------------
model2max_context = {
    # DeepSeek V4 (1M tokens context window)
    "deepseek-v4-flash": 1_000_000,
    "deepseek-v4-pro":   1_000_000,
    # DeepSeek legacy aliases (currently route to V3.2; conservative bound)
    "deepseek-chat":     128_000,
    "deepseek-reasoner": 128_000,
    # OpenAI
    "gpt-4o-mini":       128_000,
    "gpt-4o":            128_000,
    "gpt-4":             7_900,
    "gpt-4-0314":        7_900,
    "gpt-3.5-turbo":     3_900,
    "gpt-3.5-turbo-0301": 3_900,
}


class OutOfQuotaException(Exception):
    """API 密钥配额耗尽异常。"""
    def __init__(self, key, cause=None):
        super().__init__(f"No quota for key: {key}")
        self.key = key
        self.cause = cause

    def __str__(self):
        if self.cause:
            return f"{super().__str__()}. Caused by {self.cause}"
        return super().__str__()


class AccessTerminatedException(Exception):
    """API 密钥访问权限终止异常。"""
    def __init__(self, key, cause=None):
        super().__init__(f"Access terminated key: {key}")
        self.key = key
        self.cause = cause

    def __str__(self):
        if self.cause:
            return f"{super().__str__()}. Caused by {self.cause}"
        return super().__str__()


def num_tokens_from_string(string: str, model_name: str) -> int:
    """计算给定字符串在指定模型下的 token 数量。

    优先使用 tiktoken 为该模型提供的编码器；若模型无专用编码器
    （如 DeepSeek 未公开 tiktoken 编码），则回退到 cl100k_base
    进行近似计算，用于上下文长度预算。

    参数:
        string: 待计算的文本字符串。
        model_name: 模型标识符（如 "deepseek-chat", "gpt-4o"）。

    返回:
        int: token 数量。
    """
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(string))
