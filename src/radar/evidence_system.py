"""
证据系统（EvidenceSystem）：
负责从新闻文本中提取关键词，并利用维基百科与 Tavily 实时搜索进行双重来源的证据检索与立场评估。
"""

import re
import json
import logging
import requests
from typing import List, Dict, Optional
from llm_agent import Agent

logger = logging.getLogger(__name__)
from debate_config import (
    ENABLE_TAVILY,
    TAVILY_API_KEY,
    TAVILY_MAX_RESULTS,
    TAVILY_SEARCH_DEPTH,
    TAVILY_IN_INITIAL,
    TAVILY_IN_ADAPTIVE,
)


def _build_tavily_client():
    """
    惰性构建 Tavily 客户端。
    仅在 Tavily 功能启用且 API 密钥存在时才尝试导入并实例化客户端。
    这样即使环境中未安装 tavily-python 包，其他模块导入 evidence_system 也不会报错。
    仅在真正需要调用 Tavily 时才会触发导入错误。
    """
    # 如果未启用 Tavily，或 API 密钥为空，直接返回 None
    if not ENABLE_TAVILY or not TAVILY_API_KEY:
        return None
    try:
        # 动态导入 TavilyClient，避免对全局依赖的强要求
        from tavily import TavilyClient
    except ImportError:
        logger.warning("Tavily disabled: tavily-python is not installed. "
                       "Run: pip install tavily-python")
        return None
    try:
        # 使用 API 密钥实例化客户端
        return TavilyClient(api_key=TAVILY_API_KEY)
    except Exception as e:
        logger.warning("Tavily client init failed: %s", e)
        return None


class EvidenceSystem:
    """
    证据系统，负责从新闻文本中提取关键词，
    并结合维基百科和实时网页搜索（Tavily）进行双重来源的证据检索与评估。
    """

    def __init__(self, model_name: str, temperature: float = 0.2):
        """
        初始化证据系统。

        参数:
            model_name: LLM 模型名称，用于关键词提取和证据评估代理。
            temperature: 生成温度，控制回复的随机性。
        """
        self.model_name = model_name
        self.temperature = temperature
        # 创建关键词提取代理和证据评估代理
        self.keyword_extractor = self._create_keyword_extractor()
        self.evidence_evaluator = self._create_evidence_evaluator()
        # 惰性初始化 Tavily 客户端，若失败则为 None
        self.tavily_client = _build_tavily_client()
        if self.tavily_client:
            logger.info("Tavily enabled (depth=%s, top_k=%s)",
                        TAVILY_SEARCH_DEPTH, TAVILY_MAX_RESULTS)

    # ------------------------------------------------------------------
    # 内部构造方法：创建专属 Agent
    # ------------------------------------------------------------------
    def _create_keyword_extractor(self) -> Agent:
        """
        创建用于提取关键词的 Agent。
        该 Agent 会从新闻文本中抓取核心实体和关键概念。

        返回:
            配置好的关键词提取 Agent 实例。
        """
        extractor = Agent(self.model_name, "KeywordExtractor", self.temperature)
        extractor.set_meta_prompt(
            "Extract the most important entities and key concepts from the given news text. "
            "Return ONLY a JSON array of keywords, like: [\"keyword1\", \"keyword2\", \"keyword3\"]. "
            "Focus on proper nouns and factual claims that can be verified."
        )
        return extractor

    def _create_evidence_evaluator(self) -> Agent:
        """
        创建用于评估证据立场的 Agent。
        根据新闻声明和提供的证据，判断证据是支持真实、支持虚假还是中立。

        返回:
            配置好的证据评估 Agent 实例。
        """
        evaluator = Agent(self.model_name, "EvidenceEvaluator", self.temperature)
        evaluator.set_meta_prompt(
            "You are an evidence evaluator. Given a news claim and supporting evidence from Wikipedia, "
            "decide whether the evidence indicates the claim is TRUE, FALSE, or inconclusive. "
            "Respond with only one label: 'SUPPORTS_TRUE', 'SUPPORTS_FALSE', or 'NEUTRAL'."
        )
        return evaluator

    # ------------------------------------------------------------------
    # 关键词提取
    # ------------------------------------------------------------------
    def extract_keywords(self, news_text: str) -> List[str]:
        """
        从新闻文本中提取关键词列表。

        参数:
            news_text: 新闻文本内容。

        返回:
            最多 5 个关键词的列表。若提取失败则返回空列表。
        """
        try:
            response = self.keyword_extractor.ask([], news_text, self.temperature)
            # 尝试从回复中解析 JSON 数组
            keywords = self._parse_keywords_response(response)
            return keywords[:5]   # 限制最多 5 个关键词，避免过多无关查询
        except Exception as e:
            logger.warning("Keyword extraction failed: %s", e)
            return []

    def _parse_keywords_response(self, response: str) -> List[str]:
        """
        解析关键词提取 Agent 返回的文本，尝试提取出关键词列表。

        参数:
            response: Agent 的原始回复文本。

        返回:
            提取到的关键词列表；若无有效关键词则返回空列表。
        """
        try:
            # 尝试直接解析为 JSON 数组
            if response.strip().startswith('['):
                return json.loads(response.strip())

            # 尝试在回复中找到 JSON 数组片段
            json_match = re.search(r'\[.*?\]', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())

            # 回退方案：按行拆分，去除列表符号，取前若干行为关键词
            lines = [line.strip(' -•*') for line in response.split('\n') if line.strip()]
            return [line for line in lines if line and not line.startswith('[')][:4]

        except Exception:
            # 最终兜底：返回空列表，避免中断流程
            return []

    # ------------------------------------------------------------------
    # 维基百科检索
    # ------------------------------------------------------------------
    def search_wikipedia(self, keyword: str) -> Optional[Dict]:
        """
        通过 Wikipedia REST API 搜索指定关键词的页面摘要。

        参数:
            keyword: 待搜索的关键词或实体名称。

        返回:
            如果找到对应页面，则返回包含 title, extract, url, thumbnail 的字典；
            否则返回 None。
        """
        try:
            import debate_config as config
            # 动态读取语言设置，若未设置则默认使用英语
            lang = getattr(config, 'DATA_LANG', 'en')

            # 构建 Wikipedia API 请求 URL（使用页面摘要接口）
            search_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/" + keyword.replace(' ', '_')
            headers = {'User-Agent': 'DebateBot/1.0'}

            response = requests.get(search_url, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                # 提取并标准化返回信息
                return {
                    'title': data.get('title', keyword),
                    'extract': data.get('extract', ''),
                    'url': data.get('content_urls', {}).get('desktop', {}).get('page', ''),
                    'thumbnail': data.get('thumbnail', {}).get('source', '') if data.get('thumbnail') else ''
                }
            else:
                return None

        except Exception as e:
            logger.warning("Wikipedia search failed for '%s': %s", keyword, e)
            return None

    # ------------------------------------------------------------------
    # Tavily 实时网络搜索（借鉴 Tool-MAD 框架的混合检索）
    # ------------------------------------------------------------------
    def search_tavily(self, query: str) -> List[Dict]:
        """
        使用 Tavily API 进行实时网络搜索。

        根据 config.DATA_LANG 自动设置 Tavily 的 topic 和 country 参数，
        以提高检索结果对所处理数据集语种的相关性：

          DATA_LANG == "zh"  →  topic="general", country="china"
              中文数据（如 MCFEND）：用 general topic 来覆盖辟谣平台、
              门户新闻、社交媒体等多种来源；同时用 country="china"
              提升大陆中文站点的排名。
          DATA_LANG == "en"  →  topic="news"
              英文数据（如 FakeNewsDataset）：news topic 直连主流英语
              新闻源（Reuters/AP/BBC 等）。注意 Tavily 的 country 参数
              仅在 topic="general" 时生效，因此 news topic 下不再设 country。

        其它语种回退到 topic="general" 不带 country。

        返回结果被标准化为与 Wikipedia 检索结果相同的 schema，包括
        title, extract, url, thumbnail 字段，以便上下游代码统一处理。

        参数:
            query: 搜索查询词或整个声明文本。

        返回:
            标准化后的证据字典列表，若搜索失败或未启用则返回空列表。
        """
        # 客户端未初始化时直接返回空列表
        if not self.tavily_client:
            return []

        # ---- 根据 DATA_LANG 决定 topic / country ----
        # 这里按需读取 config.DATA_LANG，确保 run_radar_batch.py 在 main()
        # 中动态注入 args.lang 后立即生效。
        import debate_config as config
        lang = getattr(config, "DATA_LANG", "en")
        if lang == "zh":
            tavily_topic = "general"
            tavily_country = "china"
        elif lang == "en":
            tavily_topic = "news"
            tavily_country = None    # news topic 不支持 country
        else:
            tavily_topic = "general"
            tavily_country = None

        # 组装可选参数（仅在有意义时传入，避免给 Tavily 传 None）
        search_kwargs = dict(
            query=query,
            max_results=TAVILY_MAX_RESULTS,
            search_depth=TAVILY_SEARCH_DEPTH,
            topic=tavily_topic,
            include_answer=False,
            include_raw_content=False,
        )
        if tavily_country is not None:
            search_kwargs["country"] = tavily_country

        try:
            response = self.tavily_client.search(**search_kwargs)
        except Exception as e:
            logger.warning("Tavily search failed for '%s': %s", query, e)
            return []

        # 从响应中提取结果列表（兼容返回值是字典或直接列表的情况）
        results = response.get("results", []) if isinstance(response, dict) else []
        normalized: List[Dict] = []
        for r in results:
            content = r.get("content", "")
            # 截断过长的内容片段以提高可读性
            if len(content) > 1000:
                content = content[:1000] + "..."
            normalized.append({
                "title": r.get("title", "") or query,
                "extract": content,
                "url": r.get("url", ""),
                "thumbnail": "",
            })
        return normalized

    # ------------------------------------------------------------------
    # 证据立场评估
    # ------------------------------------------------------------------
    def evaluate_evidence_stance(self, news_text: str, evidence_info: Dict) -> str:
        """
        评估一条证据对新闻声明真实性的支持立场。

        参数:
            news_text: 新闻声明原文。
            evidence_info: 包含 title 和 extract 的证据字典。

        返回:
            'SUPPORTS_TRUE'：证据支持声明为真；
            'SUPPORTS_FALSE'：证据支持声明为假；
            'NEUTRAL'：证据与声明无关或无法判断。
        """
        evaluation_prompt = (
            f"News claim: {news_text}\n\n"
            f"Evidence from Wikipedia:\n"
            f"Title: {evidence_info['title']}\n"
            f"Content: {evidence_info['extract']}\n\n"
            f"Does this evidence support the news being TRUE, FALSE, or is it NEUTRAL?"
        )

        try:
            response = self.evidence_evaluator.ask([], evaluation_prompt, self.temperature)
            response = response.strip().upper()

            # 简单关键词匹配，优先级：SUPPORTS_TRUE > SUPPORTS_FALSE > NEUTRAL
            # 主信号：LLM 应输出完整的 SUPPORTS_TRUE / SUPPORTS_FALSE / NEUTRAL。
            # 宽松回退：单个词 TRUE/FALSE 也匹配（防御性兜底，但可能误判
            #   "The evidence shows this is NOT TRUE" 等否定句）。
            if 'SUPPORTS_TRUE' in response or 'TRUE' in response:
                return 'SUPPORTS_TRUE'
            elif 'SUPPORTS_FALSE' in response or 'FALSE' in response:
                return 'SUPPORTS_FALSE'
            else:
                return 'NEUTRAL'
        except Exception as e:
            logger.warning("Evidence evaluation failed: %s", e)
            return 'NEUTRAL'

    # ------------------------------------------------------------------
    # 核心证据收集流程
    # ------------------------------------------------------------------
    def gather_evidence(self, news_text: str) -> Dict[str, any]:
        """
        从 Wikipedia 和 Tavily 收集证据（混合检索）。

        流程：
        1. 提取关键词。
        2. 对每个关键词调用 Wikipedia 接口，获得页面摘要并评估立场。
        3. 如果启用了初始 Tavily 搜索，则直接使用完整声明作为查询词，
           获取实时网络内容并评估立场。
        4. 返回关键词列表及规范化后的证据字典。

        参数:
            news_text: 新闻声明全文。

        返回:
            字典，包含 'keywords'（关键词列表）和 'evidence'（证据字典）。
            证据字典的键形如 'wiki::关键词' 或 'tavily::索引::标题'。
        """
        logger.info("--- Evidence Gathering Phase ---")

        # 1. 提取关键词（用于 Wikipedia 分支）
        keywords = self.extract_keywords(news_text)
        logger.info("Extracted keywords: %s", keywords)

        evidence: Dict[str, Dict] = {}

        # 2. Wikipedia 分支：每个关键词返回一个页面摘要
        for keyword in keywords:
            logger.info("Searching Wikipedia for: %s", keyword)
            wiki_result = self.search_wikipedia(keyword)
            if wiki_result:
                stance = self.evaluate_evidence_stance(news_text, wiki_result)
                wiki_result['stance'] = stance
                wiki_result['source'] = 'wikipedia'
                evidence[f"wiki::{keyword}"] = wiki_result
                logger.info("Wiki: %s (Stance: %s)", wiki_result['title'], stance)
            else:
                logger.info("No Wikipedia entry for: %s", keyword)

        # 3. Tavily 分支：使用完整声明进行语义搜索（比单个关键词更有效）
        if self.tavily_client and TAVILY_IN_INITIAL:
            logger.info("Searching Tavily for the full claim")
            tavily_hits = self.search_tavily(news_text)
            for i, hit in enumerate(tavily_hits):
                stance = self.evaluate_evidence_stance(news_text, hit)
                hit['stance'] = stance
                hit['source'] = 'tavily'
                evidence[f"tavily::{i}::{hit['title'][:40]}"] = hit
                logger.info("Tavily: %s (Stance: %s)", hit['title'][:60], stance)

        return {
            'keywords': keywords,
            'evidence': evidence,
        }

    # ------------------------------------------------------------------
    # 证据过滤、格式化和辅助检查
    # ------------------------------------------------------------------
    def filter_evidence_by_stance(self, evidence_data: Dict, desired_stance: str) -> Dict:
        """
        根据立场过滤证据，仅保留与指定立场相符或中立的证据条目。

        参数:
            evidence_data: gather_evidence 返回的证据数据。
            desired_stance: 期望的立场，如 'SUPPORTS_TRUE' 或 'SUPPORTS_FALSE'。

        返回:
            过滤后的证据数据字典（结构不变）。
        """
        if not evidence_data.get('evidence'):
            return evidence_data

        filtered_evidence = {}
        for keyword, info in evidence_data['evidence'].items():
            evidence_stance = info.get('stance', 'NEUTRAL')
            # 保留与期望立场一致或中立的证据
            if evidence_stance == desired_stance or evidence_stance == 'NEUTRAL':
                filtered_evidence[keyword] = info

        return {
            'keywords': evidence_data['keywords'],
            'evidence': filtered_evidence
        }

    def format_evidence_for_debate(self, evidence_data: Dict) -> str:
        """
        将证据数据格式化为一段可供辩论 Agent 阅读的文本。

        参数:
            evidence_data: 包含 evidence 字典的数据（如 gather_evidence 的输出）。

        返回:
            格式化后的多行字符串，每条证据包含标题、摘要和来源链接。
        """
        if not evidence_data.get('evidence'):
            return "No external evidence was found to support the claims."

        # 注意：实际证据来源同时包含 Wikipedia 和 Tavily 实时网络检索，
        # 标签必须如实反映双源，否则下游 agent / 评委会误以为只有 Wiki。
        evidence_text = "**Available Evidence (from Wikipedia and Tavily web search):**\n\n"

        for keyword, info in evidence_data['evidence'].items():
            evidence_text += f"**{info['title']}:**\n"
            evidence_text += f"{info['extract'][:300]}{'...' if len(info['extract']) > 300 else ''}\n"
            evidence_text += f"Source: {info['url']}\n\n"

        return evidence_text

    def has_favorable_evidence(self, evidence_data: Dict, stance: str) -> bool:
        """
        检查当前证据中是否存在支持指定立场的条目。

        参数:
            evidence_data: gather_evidence 返回的证据数据。
            stance: 目标立场，如 'SUPPORTS_TRUE'。

        返回:
            True 若至少有一条证据的立场与输入一致，否则 False。
        """
        if not evidence_data.get('evidence'):
            return False

        for keyword, info in evidence_data['evidence'].items():
            evidence_stance = info.get('stance', 'NEUTRAL')
            if evidence_stance == stance:
                return True

        return False

    # ------------------------------------------------------------------
    # 自适应查询重写（Tool-MAD 风格）
    # ------------------------------------------------------------------
    def reformulate_query(self, claim: str, stance: str, previous_query: str,
                          opponent_argument: str) -> Optional[str]:
        """
        决定是保持原有查询还是重新生成一个更适合当前辩论轮次的新查询。

        借鉴 Tool-MAD 框架的设计，Agent 根据声明、立场、旧查询和对手的最新论点，
        输出 [Continue] 表示保留旧查询，或输出 [新查询字符串] 表示改写。
        该方法返回 None 表示保留旧查询，返回字符串则表示新查询。

        参数:
            claim: 待核查的新闻声明。
            stance: 当前辩手的立场，如 'SUPPORTS_TRUE'。
            previous_query: 上一轮使用的搜索查询（可为 None 或空字符串）。
            opponent_argument: 对手最近一次的发言内容。

        返回:
            None 若保持旧查询；str 若有新的查询词。
        """
        from debate_config import QUERY_REFORMULATION_PROMPT

        prompt = QUERY_REFORMULATION_PROMPT.format(
            claim=claim,
            stance=stance,
            previous_query=previous_query or "(none)",
            opponent_argument=opponent_argument or "(opponent has not spoken yet)",
        )

        # 使用关键词提取 Agent 执行该决策，温度设为较低以得到确定性结果
        try:
            response = self.keyword_extractor.ask([], prompt, temperature=0.2)
        except Exception as e:
            logger.warning("Query reformulation failed: %s", e)
            return None   # 失败时保守做法：保持旧查询

        # 解析 Tool-MAD 风格的方括号输出
        match = re.search(r"\[([^\[\]]+)\]", response)
        if not match:
            return None

        candidate = match.group(1).strip()
        # [Continue] 表示保持旧查询不变（由 QUERY_REFORMULATION_PROMPT 定义）
        if not candidate or candidate.lower() == "continue":
            return None
        return candidate

    # ------------------------------------------------------------------
    # 按指定查询进行一次混合检索（用于辩论中途的动态检索）
    # ------------------------------------------------------------------
    def retrieve_with_query(self, query: str, news_text: str) -> List[Dict]:
        """
        使用任意查询词执行一次混合检索（Wikipedia + Tavily），并对每条结果评估立场。

        该方法主要用于辩论过程中的自适应查询重写后，
        辩手需要获取与新查询相关的证据而无需重新运行完整的 gather_evidence。

        参数:
            query: 新构造的搜索查询词。
            news_text: 原始的新闻声明（用于立场评估）。

        返回:
            证据字典列表，每个字典包含 title, extract, url, stance, source 和 query 字段。
            若两个来源均未返回结果，则返回空列表。
        """
        hits: List[Dict] = []

        # --- Wikipedia 分支 ---
        wiki_result = self.search_wikipedia(query)
        if wiki_result:
            wiki_result['stance'] = self.evaluate_evidence_stance(news_text, wiki_result)
            wiki_result['source'] = 'wikipedia'
            wiki_result['query'] = query
            hits.append(wiki_result)

        # --- Tavily 分支 ---
        if self.tavily_client and TAVILY_IN_ADAPTIVE:
            tavily_results = self.search_tavily(query)
            for r in tavily_results:
                r['stance'] = self.evaluate_evidence_stance(news_text, r)
                r['source'] = 'tavily'
                r['query'] = query
                hits.append(r)

        return hits