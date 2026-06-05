"""RADAR (Retrieval-Augmented Debate with Adaptive Reasoning) 核心包。

包含以下模块：
  - debate_config: 系统配置（API 密钥、提示词模板、辩论参数等）
  - debate_engine: 多智能体辩论引擎（Debate 类，系统调度中心）
  - llm_agent: LLM 智能体封装（重试、记忆压缩、提供商适配）
  - evidence_system: 证据检索系统（Wikipedia + Tavily 混合检索）
  - debate_metrics: 指标计算与输出工具（混淆矩阵、F1、JSON 持久化）
  - token_utils: Token 计数与上下文窗口工具
"""
