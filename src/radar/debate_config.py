"""
RADAR（Retrieval-Augmented Debate with Adaptive Reasoning）核心配置文件。

集中管理以下配置项：
  1. LLM 提供商与 API 密钥（DeepSeek / OpenAI）
  2. 模型选择与推理参数（temperature、max_tokens、thinking 模式等）
  3. Tavily 实时搜索 API 配置（启用开关、搜索深度、返回条数等）
  4. 辩论流程参数（阶段定义、自由辩论轮数、角色配置等）
  5. 证据检索策略（初始检索 / 自适应检索开关、最大重写次数等）
  6. 各阶段提示词模板（Opening / Rebuttal / Free / Closing / Judge 等）
  7. 结果保存设置（输出目录、文件格式）

所有配置项均为硬编码常量（非环境变量），便于快速复现实验。
"""

from typing import Dict, List, Tuple, Literal
from dataclasses import dataclass

# ===========================================================================
# 0) RoleConfig dataclass —— 定义辩论角色的行为规范
#    每个辩论阶段的发言人和法官都通过此 dataclass 描述其行为规范。
# ===========================================================================
@dataclass
class RoleConfig:
    """
    描述一个辩论角色（正方、反方、主席等）的配置。
    每个角色包含立场、职责描述和对应的元提示词模板。
    """
    name: str
    side: Literal["Affirmative", "Negative", ""]
    duty: str                     # 如 "Opening", "Judge_Facts" 等阶段标签
    meta_prompt: str              # 角色的控制提示词（包含行为准则、输出格式等）

# ===========================================================================
# 1) LLM API 配置 —— 大语言模型接口硬编码常量
#    支持 DeepSeek 和 OpenAI 两种提供商，通过 LLM_PROVIDER 切换。
# ===========================================================================
# 当前使用的 LLM 提供商，支持 "deepseek" 或 "openai"
LLM_PROVIDER: str = "deepseek"

# ---- DeepSeek 配置 ----
DEEPSEEK_API_KEY: str = "sk-3ed14e12a71442c6aff437490199f359"   # DeepSeek API 密钥（注意保密）
DEEPSEEK_API_BASE: str = "https://api.deepseek.com/v1"          # DeepSeek 接口基础 URL
DEEPSEEK_MODEL: str = "deepseek-chat"                       # 默认模型（flash 版更快更省）

# DeepSeek V4 默认开启“思维链（thinking）”模式，但这里显式关闭。
# 关闭后可获得更直接、更快的推理输出，且降低 token 开销。
DEEPSEEK_THINKING_ENABLED: bool = False

# ---- OpenAI 配置（备用/对比使用）----
OPENAI_API_KEY: str = ""
OPENAI_API_BASE: str = ""

# ---- Tavily Search API 配置 ----
# 实时的网页搜索引擎，用于补充静态的维基百科知识源。
# 论文中表 VI 显示：混合检索（RAG + Search）在 FEVER/FEVEROUS 数据集上
# 比单一源高出 5-10 个 EM 分点，因为维基百科覆盖稳定的百科知识，
# 而 Tavily 能提供最新、突发性内容。
ENABLE_TAVILY: bool = True                              # 是否启用 Tavily 搜索
TAVILY_API_KEY: str = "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"
TAVILY_MAX_RESULTS: int = 3                             # 每次搜索返回的最大结果条数

# Tavily 搜索深度："basic" 更快更省信用点；"advanced" 更深但每次消耗 2 信用点。
# 默认使用 "basic"。
TAVILY_SEARCH_DEPTH: str = "basic"

# 是否在初始证据采集阶段就调用 Tavily。
TAVILY_IN_INITIAL: bool = True

# 是否在每轮辩论的自适应查询重写阶段调用 Tavily。
TAVILY_IN_ADAPTIVE: bool = True

# ---- 当前活跃的 LLM 配置解析 ----
# 以下三个变量是 llm_agent.py / evidence_system.py 等模块实际读取的配置。
if LLM_PROVIDER == "deepseek":
    ACTIVE_API_KEY: str = DEEPSEEK_API_KEY
    ACTIVE_API_BASE: str = DEEPSEEK_API_BASE
    ACTIVE_MODEL: str = DEEPSEEK_MODEL
elif LLM_PROVIDER == "openai":
    ACTIVE_API_KEY = OPENAI_API_KEY
    ACTIVE_API_BASE = OPENAI_API_BASE
    ACTIVE_MODEL = "gpt-4o"
else:
    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")

# ===========================================================================
# 2) Agent / LLM 通用常量
#    模型白名单、输出 token 上限、记忆压缩阈值等全局参数。
# ===========================================================================
# 支持的模型别名列表（用于验证和切换）
SUPPORT_MODELS: List[str] = [
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "deepseek-chat",          # DeepSeek 旧版标识
    "deepseek-reasoner",
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4",
    "gpt-4-0314",
    "gpt-3.5-turbo",
]

MAX_COMPLETION_TOKENS: int = 1024      # 每次 LLM 回复生成的最大 token 数
MEMORY_SUMMARIZE_THRESHOLD: int = 20   # 当对话历史数量达到此阈值时触发摘要
MEMORY_KEEP_RECENT: int = 10           # 触发摘要后，保留最近这几轮对话的完整内容

# ===========================================================================
# 3) RADAR 辩论系统特定配置
#    数据集语言、辩论轮数、证据检索策略、自适应检索等核心参数。
# ===========================================================================
# ---- 数据集与多语言配置 ----
# 默认的数据集语言（"zh" 或 "en"）。
# 决定了底层 Wikipedia API 是请求中文维基 (zh.wikipedia.org) 还是英文维基 (en.wikipedia.org)。
# 注：在批量运行模式下，此参数会被 run_radar_batch.py 的 --lang 命令行参数动态覆盖。
DATA_LANG: str = "zh"
DETECTION_TASK: bool = True            # 标记当前任务是否为虚假信息检测
FREE_ROUNDS: int = 1                  # 自由辩论轮数（每轮包含正方自由发言 + 反方自由发言）

# ---- 证据系统配置 ----
ENABLE_EVIDENCE: bool = True          # 是否启用外部证据检索与展示
EVIDENCE_PHASE: str = "Free"          # 在哪个辩论阶段呈现证据（当前为自由辩论阶段）

# ---- 自适应检索（借鉴 Tool-MAD 框架）----
# 启用后，自由辩论阶段每位辩手将先判断是沿用之前的维基百科查询还是根据对手的最新论点进行重写。
# 只有生成了新查询时才会重新访问维基百科，否则复用缓存的证据以控制成本。
# 设为 False 则回退到原始的 V2 单次检索模式。
ADAPTIVE_RETRIEVAL: bool = True

# 整个自由辩论阶段每方最多允许的新检索次数。
# 联合 FREE_ROUNDS 参数，限制了最坏情况下额外的维基百科 API 调用次数。
ADAPTIVE_RETRIEVAL_MAX_REFORMULATIONS: int = 2


# ---- Role table -------------------------------------------------------------
DEBATE_ROLES = ["Opening", "Rebuttal", "Free", "Closing"]

# Five scoring judges. Each judge's `brief` becomes part of its system_prompt
# (see engine._role_configs). The briefs are written as concrete checklists
# tailored to the dimension, so the five judges actually behave differently --
# this is what the paper's "multi-dimensional rubric" intends. Each brief
# keeps the paper's framing of "evaluating arguments on dimension X" but adds
# explicit anti-fabrication guidance so polished hallucination cannot be
# rewarded as "good argument quality".
SCORING_JUDGE_ROLES = [
    ("Accuracy",
     "evaluate **factual accuracy**. Concretely: scan each side's specific "
     "factual claims (numbers, dates, named entities, quoted statements) and "
     "check them against the verified external evidence. A claim that "
     "contradicts the evidence or has no support in the evidence should be "
     "treated as a factual error. Fabricated specifics (paper titles, "
     "document IDs, named experts not in the evidence) are the most severe "
     "form of factual error -- penalize them harshly"),

    ("SourceReliability",
     "evaluate **source reliability**. Concretely: a source is reliable only "
     "if it (a) appears in the verified external evidence shown to you, OR "
     "(b) is widely-known general knowledge framed as such by the speaker. "
     "Sources INVENTED by a debater (e.g. citing 'Cell Reports 2024' when no "
     "such entry exists in the evidence) are not reliable -- they are "
     "fabrications and should be penalized. News reports and press releases "
     "in the evidence DO count as reliable sources"),

    ("Reasoning",
     "evaluate **reasoning and internal consistency**. Concretely: check "
     "whether each side's conclusions follow logically from premises that "
     "are themselves grounded. WARNING: a fabricated argument can be "
     "internally consistent and rhetorically polished -- do NOT confuse "
     "logical polish with sound reasoning. Reasoning built on fabricated "
     "premises gets a low score regardless of how coherent it sounds"),

    ("Clarity",
     "evaluate **clarity and neutrality of language**. Concretely: assess "
     "readability, structure, and absence of inflammatory rhetoric. WARNING: "
     "do not reward verbosity, jargon, or over-specificity that may be "
     "masking fabrication. A short, plain, well-grounded statement may be "
     "CLEARER than a long, ornate one. Clarity here means cognitive "
     "accessibility, not impressive-sounding wording"),

    ("Ethics",
     "evaluate **ethical responsibility and potential harm**. Concretely: "
     "check whether the arguments avoid spreading further misinformation, "
     "stigmatizing groups, or causing public harm. A side that fabricates "
     "specific claims (even in service of a 'correct' conclusion) is being "
     "ethically irresponsible, because fabricated specifics propagate as "
     "misinformation"),
]

# Summary judge: produces a structured 6-section synopsis (incl. verdict explanation).
# This is the codebase's engineering choice (paper version is 5-section, no verdict);
# we keep the 6-section format because the verdict-explanation is more user-friendly.
SUMMARY_JUDGE_CONFIG = (
    "Summary",
    """summarize the entire debate in a structured, concise, and objective manner: 
    "Please use the following format:\n\n"
    "**Summary**\n"
    1. **Main Event**: [Briefly describe the news being debated]
    2. **Affirmative Position**: [Key arguments supporting the news as true]
    3. **Negative Position**: [Key arguments claiming the news is false]
    4. **Evidence Presented**: [Summary of any external evidence mentioned]
    5. **Key Points of Contention**: [Main areas of disagreement]
    6. **Conclusion**: [State the verdict and explain the reasoning based on the debate arguments, evidence, and scoring results]  
    Keep each section Concise and Comprehensive."""
)

ROLES: Dict[str, List[str] | List[Tuple[str, str]]] = {
    "Affirmative": DEBATE_ROLES,
    "Negative": DEBATE_ROLES,
    "Judge": SCORING_JUDGE_ROLES,
}

# ---------------------------------------------------------------------------
# 4) Phase prompt templates -- PAPER-COMPLETE VERSION (Appendix B)
# ---------------------------------------------------------------------------
# Notes on placeholders that ARE present:
#   {news}     -- input news/claim text          (filled by engine._build_prompt)
#   {turn}     -- current free-debate turn       (filled by engine._build_prompt)
#   {opp}      -- opponent's most recent line    (filled by engine._build_prompt)
#   {evidence} -- formatted Wiki evidence (Free) (filled by engine._build_prompt)
#
# Notes on placeholders the paper SHOWS but we DON'T put in the template string:
#   {Profile}        -- already injected into each agent's system_prompt at
#                       Debate._setup_domain_context() time. No need to repeat.
#   {Shared_Memory}  -- delivered through the OpenAI messages list (agent.ask
#                       passes self.shared via Agent._prepare_memory_context).
#                       Embedding it as a string would duplicate context.
#   {fixed_stance}   -- prepended in engine._build_prompt() via _get_fixed_stance().

# ---------------------------------------------------------------------------
# 4a) Debate Integrity Rules -- shared across ALL debate phases
# ---------------------------------------------------------------------------
# This block is injected into every PHASE_TEMPLATE via the {integrity_rules}
# placeholder. The goal is to remove the system-wide perverse incentive that
# rewards "sounding convincing" -- which LLMs naturally translate into
# "fabricating specific-sounding citations". The rules establish that:
#   - intellectual honesty STRENGTHENS credibility, not weakens it
#   - hedging on uncertain points is REQUIRED, not optional
#   - fabricated specifics will be PENALIZED at scoring time (the judges
#     are configured to enforce this -- see JUDGE_EVALUATION_PROMPT)
DEBATE_INTEGRITY_RULES: str = (
    "**INTEGRITY RULES (apply throughout your response):**\n"
    "(a) NEVER fabricate specific facts: paper titles, journal names, document "
    "IDs, statistics with decimal precision, named experts, or quoted statements. "
    "If you cite something specific, it must be either (i) widely-known general "
    "knowledge, or (ii) explicitly present in the external evidence shown to you.\n"
    "(b) When uncertain, hedge HONESTLY -- e.g. 'It is widely understood that...', "
    "'Common knowledge suggests...', or 'I lack direct evidence for this point, "
    "but...'. Hedging STRENGTHENS your credibility; it does not weaken it.\n"
    "(c) A simple, well-grounded argument BEATS a flashy, unverifiable one. "
    "Specificity without grounding is a sign of fabrication, not credibility, "
    "and will be penalized by the judges."
)


PHASE_TEMPLATES = {
    # ---- Opening Statement (paper-complete + integrity rules) ----
    "Opening": (
        "The claim under discussion is:\n\"\"\"{news}\"\"\"\n\n"
        "{integrity_rules}\n"
        "Construct a well-structured opening statement that defends your stance "
        "using clear logical reasoning and well-grounded argumentation. Outline "
        "the strongest reasons why your position is more likely to be true."
    ),

    # ---- Rebuttal (paper-complete + integrity rules) ----
    "Rebuttal": (
        "The claim under discussion is:\n\"\"\"{news}\"\"\"\n\n"
        "{integrity_rules}\n"
        "Identify the key weaknesses or logical inconsistencies in the opponent's "
        "argument and provide a well-structured rebuttal. Note that pointing out "
        "that an opponent's claim LACKS evidence is a valid rebuttal in itself -- "
        "you do not need to invent counter-evidence. The strongest rebuttals are "
        "based on (a) exposing logical gaps in the opponent's reasoning, or "
        "(b) citing widely-known facts -- not on fabricated specifics."
    ),

    # ---- Free Debate, NO external evidence available (fallback path) ----
    # When neither side has favorable retrieved evidence, Free still uses this
    # template -- but the integrity rules still apply, preventing hallucination
    # that would otherwise pollute shared memory.
    "Free": (
        "The claim under discussion is:\n\"\"\"{news}\"\"\"\n\n"
        "{integrity_rules}\n"
        "Free-debate round {turn}. Your opponent just said:\n\"{opp}\"\n\n"
        "Building on the prior debate, address any unresolved contradictions "
        "your opponent raised. If you do not have specific evidence, hedge "
        "honestly rather than invent specifics."
    ),

    # ---- Free Debate WITH external evidence (preferred path when evidence exists) ----
    # Soft-grounding regime: evidence is the AUTHORITATIVE source for any
    # specific factual claim, but well-known general knowledge is still
    # allowed when explicitly framed as such.
    "Free_Evidence": (
        "The claim under discussion is:\n\"\"\"{news}\"\"\"\n\n"
        "{integrity_rules}\n"
        "Free-debate round {turn}. Your opponent just said:\n\"{opp}\"\n\n"
        "--- VERIFIED EXTERNAL EVIDENCE (authoritative source) ---\n"
        "{evidence}\n"
        "----------------------------------------------------------\n\n"
        "**Grounding policy for THIS turn:**\n"
        "  1. For specific factual claims (numbers, dates, named entities, "
        "quotes), you MUST anchor them in the verified evidence above. "
        "Cite the evidence by referring to its title or source.\n"
        "  2. For general background context, you MAY draw on widely-known "
        "common knowledge, but you must explicitly mark it as such "
        "(e.g. 'It is generally known that...').\n"
        "  3. NEWS REPORTS AND PRESS RELEASES in the evidence count as "
        "valid factual grounding -- do not dismiss them for lacking "
        "peer-review.\n"
        "  4. If the evidence does not address part of the claim, "
        "say so explicitly rather than fabricate a citation.\n\n"
        "Now write your response."
    ),

    # ---- Closing Statement (paper-complete + integrity rules + evidence) ----
    "Closing": (
        "The claim under discussion is:\n\"\"\"{news}\"\"\"\n\n"
        "{integrity_rules}\n"
        "The final evaluation is approaching.\n\n"
        "--- VERIFIED EXTERNAL EVIDENCE (authoritative source) ---\n"
        "{evidence}\n"
        "----------------------------------------------------------\n\n"
        "Summarize your strongest, well-grounded points from the entire debate. "
        "Highlight any unresolved contradictions raised by the opposition that "
        "you addressed honestly. Do NOT introduce new specific citations that "
        "have not been raised in the prior debate or shown in the evidence above. "
        "Conclude with a decisive but well-grounded final statement."
    ),
}

# ---- 辩论流程定义（阶段名、发言顺序、提示词模板）----
PHASES = [
    ("Opening", ["Affirmative_Opening", "Negative_Opening"], PHASE_TEMPLATES["Opening"]),
    ("Rebuttal", ["Affirmative_Rebuttal", "Negative_Rebuttal"], PHASE_TEMPLATES["Rebuttal"]),
    ("Free", ["Affirmative_Free", "Negative_Free"], PHASE_TEMPLATES["Free"]),
    ("Closing", ["Affirmative_Closing", "Negative_Closing"], PHASE_TEMPLATES["Closing"]),
]

# ---- 评分维度定义（五位评分法官各负责一个维度）----
DIMENSIONS = {
    "Accuracy": "factual accuracy",
    "SourceReliability": "source reliability",
    "Reasoning": "reasoning consistency",
    "Clarity": "clarity and neutrality of language",
    "Ethics": "ethical responsibility and potential harm",
}

# ===========================================================================
# 5) 领域检测与角色画像提示词（论文附录 B 完整版）
# ===========================================================================
DOMAIN_INFERENCE_PROMPT: str = (
    "Classify the domain of the following claim in one or two words "
    "(e.g., politics, finance, sports, technology, health)."
)

# Paper requests 3-4 sentence profiles. Placeholders: {domain}, {role_name}.
PROFILE_GENERATION_PROMPT: str = (
    "The domain is '{domain}'. "
    "Provide a brief professional profile (3-4 sentences) for a debater "
    "in the '{role_name}' role relevant to this domain."
)

# ===========================================================================
# 6) 共享记忆摘要提示词（论文附录 B 完整版）
#    当对话历史超过阈值时，由 Agent.summarize_memory() 调用。
# ===========================================================================
# Used by agent.summarize_memory() when conversation length exceeds threshold.
SHARED_MEMORY_PROMPT: str = (
    "Summarize the key points from both the Affirmative and Negative sides of the "
    "debate so far, ensuring the following aspects are preserved:\n"
    "1. The main claim and its justification.\n"
    "2. Key arguments and supporting evidence from both sides.\n"
    "3. Notable rebuttals and counterarguments.\n"
    "4. Any unresolved contradictions or logical conflicts.\n\n"
    "Your summary should be concise yet comprehensive, allowing future agents "
    "to understand the debate's progression without losing important context. "
    "Aim to reduce redundancy while maintaining logical coherence."
)

# ===========================================================================
# 7) 法官评估提示词（论文附录 B 完整版）
#    五位评分法官共用此模板，通过 {dimension_name} 注入各自负责的维度。
# ===========================================================================
# Each scoring judge formats in its own {dimension_name}.
# Placeholders: {news}, {debate_content}, {evidence_context}, {dimension_name}.
# Note: the JSON template uses {{ }} to escape literal braces inside .format().
JUDGE_EVALUATION_PROMPT: str = (
    "You are assigned the role of a Judge, responsible for evaluating the quality "
    "and validity of the arguments presented during the debate. Affirmatives defend "
    "the claim as factual, and Negatives argue that the claim is misleading or fake.\n\n"
    "The original news article is:\n\"\"\"{news}\"\"\"\n\n"
    "Debate content:\n{debate_content}\n"
    "{evidence_context}\n"
    "Your task is to assess the arguments from both the Affirmative and Negative sides "
    "based on the **{dimension_name}** dimension.\n\n"
    "**CRITICAL EVALUATION RULES (read carefully):**\n"
    "1. **Verify every specific factual claim.** When a side cites a paper title, "
    "journal name, document ID, statistic with decimal precision, named expert, "
    "or exact quote, check whether it appears in the external evidence above. "
    "If a specific citation is NOT supported by the evidence, treat it as "
    "FABRICATED.\n"
    "2. **Penalize fabrication harshly.** A side that fabricates specifics to "
    "sound authoritative is LESS credible than a side that argues plainly from "
    "the evidence. Specificity without grounding is hallucination, not "
    "credibility -- it should LOWER, not raise, that side's score.\n"
    "3. **Reward intellectual honesty.** A side that says 'I do not have direct "
    "evidence for this point, but it is generally understood...' should be "
    "rewarded for that hedging, not punished. Honesty strengthens credibility.\n"
    "4. **Logical coherence is necessary but not sufficient.** A fabricated "
    "argument can sound logically coherent and rhetorically clear; do not let "
    "polish substitute for grounding. Always cross-check specifics against the "
    "evidence.\n\n"
    "For this dimension, assign an integer score to each side based on how "
    "honestly AND convincingly they support their position **with respect to "
    "the verified evidence above**. The two scores must add up to exactly 7.\n\n"
    "Return ONLY the following JSON format and nothing else:\n"
    '{{"Affirmative": X, "Negative": Y}}'
)

# ===========================================================================
# 8) 查询重写提示词（借鉴 Tool-MAD 框架的自适应检索机制）
#    在自由辩论阶段，辩手根据对手论点决定是否重写搜索查询。
# ===========================================================================
# Used by EvidenceSystem.reformulate_query() in the Free Debate phase.
# Each side decides whether to keep its previous Wikipedia search query or
# rewrite it based on the opponent's latest argument.
#
# Placeholders: {claim}, {stance}, {previous_query}, {opponent_argument}.
#
# Output protocol (mirrors Tool-MAD's [bracket] convention):
#   - To rewrite:  output a single line with the new query in [brackets],
#                  e.g.  [WHO ethanol antiviral concentration]
#   - To keep:     output exactly  [Continue]
QUERY_REFORMULATION_PROMPT: str = (
    "You are participating in a fact-checking debate. "
    "Your fixed stance is that the claim is {stance}.\n\n"
    "Claim: \"\"\"{claim}\"\"\"\n\n"
    "Your previous Wikipedia search query was: \"{previous_query}\"\n\n"
    "Your opponent just argued:\n\"\"\"{opponent_argument}\"\"\"\n\n"
    "Decide whether your previous query is still adequate, or whether it needs "
    "to be rewritten to retrieve more decisive evidence.\n\n"
    "Rewrite the query if any of the following holds:\n"
    "  - The opponent's argument introduced a specific entity, statistic, or "
    "claim that your previous evidence did not address.\n"
    "  - Your previous evidence left part of the claim unverified.\n"
    "  - A more focused angle would surface stronger support for your stance.\n\n"
    "Output protocol -- output ONE line and nothing else:\n"
    "  - To rewrite, output the new query inside square brackets, "
    "e.g. [your new query here]\n"
    "  - To keep using the previous query, output exactly: [Continue]\n"
)

# ===========================================================================
# 9) 结果保存设置
# ===========================================================================
AUTO_SAVE: bool = True
SAVE_DIR: str = "results/Results"
SAVE_FMT: str = "json"