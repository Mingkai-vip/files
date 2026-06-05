"""
RADAR 多智能体辩论引擎（Debate Engine）。

本模块是 RADAR 系统的核心，实现了完整的多智能体辩论流程：
  - 领域感知的角色配置与画像生成
  - 外部证据检索与注入（Wikipedia + Tavily 混合检索）
  - 自适应查询重写（借鉴 Tool-MAD 框架，在自由辩论阶段动态优化搜索策略）
  - 多阶段辩论流程（Opening → Rebuttal → Free → Closing）
  - 多维度评分与最终裁决
  - 结果持久化（JSON / 文本格式）

核心类 Debate 是整个系统的调度中心，协调各 Agent（正方、反方、法官）的交互。
"""

import os
import re
import json
import itertools
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)
from typing import List, Dict, Optional

from debate_config import (ROLES, PHASES, DIMENSIONS, FREE_ROUNDS, SAVE_DIR, SAVE_FMT,
                    AUTO_SAVE, RoleConfig, ENABLE_EVIDENCE, EVIDENCE_PHASE,
                    PHASE_TEMPLATES, SCORING_JUDGE_ROLES, SUMMARY_JUDGE_CONFIG,
                    ACTIVE_MODEL,
                    DOMAIN_INFERENCE_PROMPT, PROFILE_GENERATION_PROMPT,
                    JUDGE_EVALUATION_PROMPT,
                    DEBATE_INTEGRITY_RULES,
                    ADAPTIVE_RETRIEVAL,
                    ADAPTIVE_RETRIEVAL_MAX_REFORMULATIONS)
from llm_agent import build_agent, Agent
from evidence_system import EvidenceSystem


class Debate:
    """
    多智能体辩论系统核心类。
    负责组织一场完整的辩论，包括领域感知的角色配置、证据检索与注入、
    自适应查询重写、多阶段辩论以及最终裁决。
    """

    def __init__(self, *, model_name: str = ACTIVE_MODEL, T=1, sleep=1):
        """
        初始化辩论实例。

        参数:
            model_name: LLM 模型名称。
            T: 智能体对话时的温度参数（控制随机性）。
            sleep: 每次智能体调用后的休眠时间（速率限制）。
        """
        self.model_name, self.T, self.sleep = model_name, T, sleep

        # shared: 所有参与方（LLM）共享的完整对话历史，格式为 [{"role": ..., "content": ...}]
        self.shared: List[Dict] = []

        # transcript: 供人类阅读或保存的简洁版对话记录
        self.transcript: List[Dict] = []

        # 新闻所属领域（例：科技、政治）
        self.domain: str = ""

        # 每个辩论角色（正方、反方）的领域相关背景描述
        self.profiles: Dict[str, str] = {}

        # 初始化所有角色（正方、反方、法官）的智能体
        self.agents = self._init_agents()

        # 如果启用了外部证据，则创建证据系统实例
        self.evidence_system = EvidenceSystem(model_name, T) if ENABLE_EVIDENCE else None

        # 存储原始证据数据（包含所有检索结果）
        self.evidence_data: Optional[Dict] = None

        # 正方有利的证据子集（立场为 SUPPORTS_TRUE 或 NEUTRAL）
        self.affirmative_evidence: Optional[Dict] = None

        # 反方有利的证据子集（立场为 SUPPORTS_FALSE 或 NEUTRAL）
        self.negative_evidence: Optional[Dict] = None

        # ---- 自适应检索状态（借鉴 Tool-MAD） ----
        # 每方当前使用的 Wikipedia 查询字符串
        self._current_query: Dict[str, str] = {"Affirmative": "", "Negative": ""}
        # 每方在整个自由辩论阶段已执行的查询重写次数（上限由配置控制）
        self._reformulation_count: Dict[str, int] = {"Affirmative": 0, "Negative": 0}
        # 查询重写的完整日志（用于保存和分析）
        self._reformulation_log: List[Dict] = []

    # ==================================================================
    # 内部：角色配置与智能体初始化
    # ==================================================================
    def _create_role_configs(self) -> List[RoleConfig]:
        """
        根据全局配置生成所有角色的 RoleConfig 列表。
        包括辩论正反方的各阶段发言人、各个评分法官以及总结法官。
        """
        cfgs = []
        # 遍历配置中的各类角色
        for side, duties in ROLES.items():
            if side == "Judge":
                # 评分法官
                cfgs.extend(self._create_judge_configs(duties))
            else:
                # 正方/反方辩论角色
                cfgs.extend(self._create_debate_configs(side, duties))

        # 单独添加总结法官
        cfgs.append(self._create_summary_judge_config())
        return cfgs

    def _create_judge_configs(self, duties: List[tuple]) -> List[RoleConfig]:
        """根据法官职责列表生成评分法官配置。"""
        return [
            RoleConfig(
                name=f"Judge_{duty}",
                side="",
                duty=duty,
                meta_prompt=f"You are a judge; please {brief}."
            )
            for duty, brief in duties
        ]

    def _create_summary_judge_config(self) -> RoleConfig:
        """生成总结法官配置。"""
        duty, brief = SUMMARY_JUDGE_CONFIG
        return RoleConfig(
            name=f"Judge_{duty}",
            side="",
            duty=duty,
            meta_prompt=f"You are a judge; please {brief}."
        )

    def _create_debate_configs(self, side: str, duties: List[str]) -> List[RoleConfig]:
        """
        根据己方立场（正方 / 反方）和各阶段职责生成辩论角色配置。
        每个角色会携带固定的立场描述，并被鼓励利用证据支持己方观点。
        """
        stance = (
            "You believe the news is true and need to argue in its favor."
            if side == "Affirmative"
            else "You believe the news is false and need to argue against it."
        )
        return [
            RoleConfig(
                name=f"{side}_{duty}",
                side=side,
                duty=duty,
                meta_prompt=(
                    f"You are the {duty.lower()} speaker on the {side.lower()} side.\n"
                    f"{stance}\n"
                    "When evidence is provided, analyze it carefully and use it to support your arguments. "
                    "If the evidence doesn't support your position, you may choose to focus on other aspects of your argument."
                )
            )
            for duty in duties
        ]

    def _init_agents(self) -> Dict[str, Agent]:
        """根据角色配置创建所有的智能体实例，返回名称到 Agent 的映射。"""
        cfgs = self._create_role_configs()
        return {c.name: build_agent(c, self.model_name, self.T, self.sleep) for c in cfgs}

    # ==================================================================
    # 辅助工具方法
    # ==================================================================
    def _get_fixed_stance(self, speaker: str) -> str:
        """根据发言人身份返回固定立场提示文本。"""
        stance_map = {
            "Affirmative": "**Your fixed stance is that the news is true.**",
            "Negative": "**Your fixed stance is that the news is false.**"
        }
        return stance_map.get(speaker.split('_')[0], "")

    def _record(self, role: str, prompt: str, reply: str):
        """将一轮发言同时记录到共享上下文和简洁版对话记录中。"""
        # 添加到共享上下文（所有智能体可见的完整历史）
        self.shared.extend([
            {"role": "user", "content": f"{role}: {prompt}"},
            {"role": "assistant", "content": f"{role}: {reply}"}
        ])

        # 添加到 transcript：如果上一条发言也是同一个角色，则合并；否则新增条目
        if self.transcript and self.transcript[-1]["speaker"] == role:
            self.transcript[-1]["text"] += "\n\n" + reply
        else:
            self.transcript.append({"speaker": role, "text": reply})

    def _ask(self, role: str, prompt: str) -> str:
        """让指定角色执行一次发言，并记录结果。"""
        agent = self.agents[role]
        reply = agent.ask(self.shared, prompt, temperature=self.T)
        self._record(role, prompt, reply)
        logger.info("%s: %s", role, reply[:200] + ("..." if len(reply) > 200 else ""))
        return reply

    def _last(self, role: str) -> str:
        """
        从共享历史中提取指定角色最近一次发言的纯文本内容。
        用于获取对手的最新论点或之前自己的发言。
        """
        for m in reversed(self.shared):
            if m["role"] == "assistant" and m["content"].startswith(f"{role}:"):
                return m["content"].split(":", 1)[1].strip()
        return ""

    def _opponent(self, role: str) -> str:
        """根据角色名返回对手角色名（Affirmative ↔ Negative）。"""
        return (role.replace("Affirmative", "Negative")
                if "Affirmative" in role
                else role.replace("Negative", "Affirmative"))

    # ==================================================================
    # 领域感知与角色画像
    # ==================================================================
    def _detect_domain(self, news_text: str) -> str:
        """使用单次 LLM 调用检测新闻所属领域（如科技、政治）。"""
        detector = Agent(self.model_name, "DomainDetector", temperature=0.0)
        detector.set_meta_prompt(DOMAIN_INFERENCE_PROMPT)
        return detector.ask([], news_text).strip()

    def _generate_profiles(self, domain: str) -> Dict[str, str]:
        """
        为每个辩论角色生成领域相关的专业背景描述（3-4 句）。
        法官不生成领域画像（按论文设计，仅辩手携带领域角色）。
        """
        profiles = {}
        for role_name, agent in self.agents.items():
            if not role_name.startswith("Judge"):
                prompt = PROFILE_GENERATION_PROMPT.format(
                    domain=domain, role_name=role_name
                )
                profiles[role_name] = agent.ask([], prompt, temperature=1).strip()
        return profiles

    def _setup_domain_context(self, news_text: str):
        """
        检测新闻领域，生成角色画像，并将领域和画像注入到每个辩论角色的系统提示中。
        这样每个辩手在辩论开始前就会拥有相关专业背景。
        """
        self.domain = self._detect_domain(news_text)
        self.profiles = self._generate_profiles(self.domain)

        for role_name, agent in self.agents.items():
            if not role_name.startswith("Judge"):
                original = agent.system_prompt
                agent.set_meta_prompt(
                    f"{original}\nDomain: {self.domain}\n"
                    f"Profile: {self.profiles.get(role_name, '')}"
                )

    # ==================================================================
    # 证据收集与管理
    # ==================================================================
    def _gather_evidence(self, news_text: str):
        """
        收集所有证据并按立场分类。
        - 调用证据系统提取关键词、查询 Wikipedia 和 Tavily，评估每条证据的立场。
        - 将结果分为正方有利（SUPPORTS_TRUE）和反方有利（SUPPORTS_FALSE）两个子集。
        - 同时为自适应检索初始化每方的初始查询（使用第一个关键词）。
        """
        if self.evidence_system and ENABLE_EVIDENCE:
            self.evidence_data = self.evidence_system.gather_evidence(news_text)

            self.affirmative_evidence = self.evidence_system.filter_evidence_by_stance(
                self.evidence_data, 'SUPPORTS_TRUE'
            )
            self.negative_evidence = self.evidence_system.filter_evidence_by_stance(
                self.evidence_data, 'SUPPORTS_FALSE'
            )

            total_evidence = len(self.evidence_data['evidence'])
            aff_evidence = len(self.affirmative_evidence['evidence'])
            neg_evidence = len(self.negative_evidence['evidence'])

            evidence_summary = (
                f"Evidence gathered: {total_evidence} Wikipedia entries found. "
                f"Affirmative favorable: {aff_evidence}, Negative favorable: {neg_evidence}"
            )
            self.transcript.append({"speaker": "Evidence_System", "text": evidence_summary})
            logger.info("%s", evidence_summary)

            # 初始化每方的当前查询，使用第一个关键词作为种子
            if ADAPTIVE_RETRIEVAL and self.evidence_data.get("keywords"):
                seed = self.evidence_data["keywords"][0]
                self._current_query["Affirmative"] = seed
                self._current_query["Negative"] = seed

    # ==================================================================
    # 自适应检索（借鉴 Tool-MAD 框架）
    # ==================================================================
    def _adaptive_retrieve_for_speaker(self, speaker: str, news_text: str) -> None:
        """
        在自由辩论阶段，每位发言者发言前决定是否重写搜索查询。
        若对方的最新论点需要新的证据支持，则通过 evidence_system 重新检索，
        并将新证据注入到全局证据池和己方证据子集。
        """
        if not ADAPTIVE_RETRIEVAL or not self.evidence_system or not self.evidence_data:
            return

        side = "Affirmative" if speaker.startswith("Affirmative") else "Negative"
        target_stance = "SUPPORTS_TRUE" if side == "Affirmative" else "SUPPORTS_FALSE"

        # 检查是否已达重写次数上限
        if self._reformulation_count[side] >= ADAPTIVE_RETRIEVAL_MAX_REFORMULATIONS:
            return

        opponent_speaker = self._opponent(speaker)
        opponent_argument = self._last(opponent_speaker) or ""

        # 让证据系统决定是否重写查询
        new_query = self.evidence_system.reformulate_query(
            claim=news_text,
            stance="true" if side == "Affirmative" else "false",
            previous_query=self._current_query.get(side, ""),
            opponent_argument=opponent_argument,
        )

        if new_query is None:
            # 保持原查询，记录日志
            self._reformulation_log.append({
                "speaker": speaker, "action": "continue",
                "query": self._current_query.get(side, ""),
            })
            return

        # 执行新的混合检索
        logger.info("%s rewrites query: %r -> %r", speaker, self._current_query.get(side, ''), new_query)
        new_entries = self.evidence_system.retrieve_with_query(new_query, news_text)
        self._reformulation_count[side] += 1
        self._current_query[side] = new_query

        if not new_entries:
            self._reformulation_log.append({
                "speaker": speaker, "action": "rewrite_no_hit", "query": new_query,
            })
            return

        # 将新证据注入全局证据池和己方有利/中立的证据池
        side_pool = (self.affirmative_evidence
                     if side == "Affirmative" else self.negative_evidence)

        injected_into_side = 0
        hit_titles = []
        for i, entry in enumerate(new_entries):
            # 证据键命名规范：adaptive::立场::查询词::来源::序号
            # 与初始检索的 "wiki::关键词" / "tavily::序号::标题" 格式区分
            key = f"adaptive::{side}::{new_query}::{entry.get('source', 'src')}::{i}"
            self.evidence_data["evidence"][key] = entry

            # 仅将立场相符或中立的证据注入己方池
            if entry["stance"] in (target_stance, "NEUTRAL"):
                side_pool["evidence"][key] = entry
                injected_into_side += 1
            hit_titles.append(f"[{entry.get('source', '?')}] {entry.get('title', '')}"[:80])

        self._reformulation_log.append({
            "speaker": speaker, "action": "rewrite_hit",
            "query": new_query,
            "n_hits": len(new_entries),
            "n_injected": injected_into_side,
            "stances": [e["stance"] for e in new_entries],
            "titles": hit_titles,
            "sources": [e.get("source", "?") for e in new_entries],
        })

        self.transcript.append({
            "speaker": "Evidence_System",
            "text": (f"{speaker} rewrote its query to '{new_query}' and "
                     f"retrieved {len(new_entries)} new entries "
                     f"({injected_into_side} useful for its stance)"),
        })

    # ==================================================================
    # 辩论阶段运行
    # ==================================================================
    def _get_speakers_sequence(self, phase: str, speakers: List[str]):
        """
        根据阶段获取发言者序列：
        - 非自由辩论阶段按配置顺序发言；
        - 自由辩论阶段交替发言 FREE_ROUNDS 轮。
        """
        if phase != "Free":
            return speakers
        return list(itertools.islice(itertools.cycle(speakers), 2 * FREE_ROUNDS))

    def _get_evidence_for_speaker(self, speaker: str) -> Optional[Dict]:
        """
        返回对当前发言者有利的证据数据（如有）。
        如果没有任何有利证据，则返回 None 并打印一条说明。
        """
        if not ENABLE_EVIDENCE or not self.evidence_data:
            return None

        if speaker.startswith("Affirmative"):
            if self.evidence_system.has_favorable_evidence(self.affirmative_evidence, 'SUPPORTS_TRUE'):
                return self.affirmative_evidence
            else:
                logger.info("%s chooses not to present evidence (no favorable evidence found)", speaker)
                return None
        elif speaker.startswith("Negative"):
            if self.evidence_system.has_favorable_evidence(self.negative_evidence, 'SUPPORTS_FALSE'):
                return self.negative_evidence
            else:
                logger.info("%s chooses not to present evidence (no favorable evidence found)", speaker)
                return None

        return None

    def _build_prompt(self, speaker: str, template: str, news_text: str, turn: int, phase: str) -> str:
        """
        为某位发言者构建本轮发言的完整提示词。
        根据阶段和证据配置，可能注入证据文本。

        采用基于 re.findall 的"按需 format"策略：只把模板里实际出现的占位符
        填入，避免某个模板新增 / 删除占位符时调用方忘记同步。
        """
        import re as _re
        stance_reminder = self._get_fixed_stance(speaker)
        opp_text = self._last(self._opponent(speaker))

        # 选择实际使用的 template (Free 阶段可能切换到 Free_Evidence)
        # 同时计算应注入的 evidence_text（仅在该 template 需要时使用）
        evidence_text: Optional[str] = None
        active_template = template

        if ENABLE_EVIDENCE and self.evidence_data:
            if phase == "Free":
                # 自由辩论前先尝试自适应检索
                self._adaptive_retrieve_for_speaker(speaker, news_text)

                speaker_evidence = self._get_evidence_for_speaker(speaker)
                if speaker_evidence and speaker_evidence.get('evidence'):
                    evidence_text = self.evidence_system.format_evidence_for_debate(speaker_evidence)
                    active_template = PHASE_TEMPLATES["Free_Evidence"]
                    logger.info("%s presenting evidence (%d favorable entries)",
                               speaker, len(speaker_evidence['evidence']))
                # 否则保持默认 Free 模板（无 evidence 占位符）

            elif phase == "Closing":
                # Closing 模板含 {evidence} 占位符；总要填一个值
                speaker_evidence = self._get_evidence_for_speaker(speaker)
                if speaker_evidence and speaker_evidence.get('evidence'):
                    evidence_text = self.evidence_system.format_evidence_for_debate(speaker_evidence)
                else:
                    evidence_text = "(No favorable external evidence retrieved for your stance.)"

        # 公共字段池：模板里实际有什么占位符，就只填什么
        all_fields = {
            "news": news_text,
            "turn": turn,
            "opp": opp_text,
            "evidence": evidence_text if evidence_text is not None else "",
            "integrity_rules": DEBATE_INTEGRITY_RULES,
        }
        # 动态占位符发现：用正则提取模板中实际出现的 {xxx} 占位符，
        # 只填入模板需要的字段，避免模板增删占位符时调用方忘记同步。
        needed = set(_re.findall(r"\{(\w+)\}", active_template))
        kwargs = {k: v for k, v in all_fields.items() if k in needed}
        base_prompt = active_template.format(**kwargs)

        return f"{stance_reminder}\n\n{base_prompt}" if stance_reminder else base_prompt

    def _run_debate_phases(self, news_text: str):
        """按配置依次执行所有辩论阶段（Opening, Rebuttal, Free, Closing 等）。"""
        for phase, speakers, tpl in PHASES:
            logger.info("--- %s ---", phase)

            # 如果证据阶段为当前阶段且尚未收集证据，则触发证据收集
            if phase == EVIDENCE_PHASE and ENABLE_EVIDENCE and not self.evidence_data:
                self._gather_evidence(news_text)

            seq = self._get_speakers_sequence(phase, speakers)
            for turn, sp in enumerate(seq, 1):
                prompt = self._build_prompt(sp, tpl, news_text, turn, phase)
                self._ask(sp, prompt)

    # ==================================================================
    # 评判与保存
    # ==================================================================
    def _judge(self, news_text: str):
        """
        执行评判阶段：
        1. 多位评分法官从多个维度打分。
        2. 综合得分得出最终判决。
        3. 总结法官生成最终摘要。
        """
        logger.info("--- Scoring Phase ---")
        scores = self._calculate_scores(news_text)
        verdict = self._determine_verdict(scores)

        logger.info("--- Summary Phase ---")
        summary = self._get_debate_summary_with_verdict(news_text, scores, verdict)

        logger.info("Scores: Affirmative=%d  Negative=%d", scores['Affirmative'], scores['Negative'])
        logger.info("Verdict: %s", verdict)

        # 将结果存为实例属性，方便外部调用
        self.last_scores = scores
        self.last_verdict = verdict
        self.last_summary = summary

        if AUTO_SAVE:
            self._save(news_text, summary, scores, verdict)

    def _calculate_scores(self, news_text: str) -> Dict[str, int]:
        """
        五位评分法官分别从五个维度（如逻辑、证据使用等）给出 Affirmative 和 Negative 的得分。
        采用论文附录 B 中完整的评分提示词，显式注入维度名称。
        """
        scores = {"Affirmative": 0, "Negative": 0}

        # 共享的证据上下文（所有法官可见）
        # 注意：实际证据来源同时包含 Wikipedia（百科知识）和 Tavily（实时网络
        # 检索），如果只标 Wikipedia 会误导评委低估 Tavily 来源（如腾讯较真、
        # AFP Fact Check 等权威事实核查平台）的可信度。
        evidence_context = ""
        if self.evidence_data and ENABLE_EVIDENCE:
            evidence_context = (
                "\nVerified external evidence "
                "(retrieved from Wikipedia and real-time web search via Tavily):\n"
                f"{self.evidence_system.format_evidence_for_debate(self.evidence_data)}\n"
            )

        debate_content = self._get_debate_content()

        for duty, _brief in SCORING_JUDGE_ROLES:
            dimension_name = DIMENSIONS.get(duty, duty)
            judge_prompt = JUDGE_EVALUATION_PROMPT.format(
                news=news_text,
                debate_content=debate_content,
                evidence_context=evidence_context,
                dimension_name=dimension_name,
            )
            judge = self.agents[f"Judge_{duty}"]
            res = self._ask(judge.name, judge_prompt)
            scores["Affirmative"] += self._extract(res, "Affirmative")
            scores["Negative"] += self._extract(res, "Negative")

        return scores

    def _get_debate_content(self) -> str:
        """
        提取纯辩论内容（排除证据系统和法官的发言），用于提供给评分法官。
        """
        debate_content = []
        for entry in self.transcript:
            if not entry["speaker"].startswith("Judge") and entry["speaker"] != "Evidence_System":
                debate_content.append(f"{entry['speaker']}: {entry['text']}")
        return "\n\n".join(debate_content)

    def _get_debate_summary_with_verdict(self, news_text: str, scores: Dict[str, int], verdict: str) -> str:
        """让总结法官基于评分和判决生成最终摘要。"""
        summary_judge = self.agents["Judge_Summary"]

        debate_content = self._get_debate_content()
        evidence_context = ""
        if self.evidence_data and ENABLE_EVIDENCE:
            evidence_context = f"\n\nEvidence from Wikipedia:\n{self.evidence_system.format_evidence_for_debate(self.evidence_data)}"

        summary_prompt = (
            f"The original news article is:\n{news_text}\n"
            f"Debate content:\n{debate_content}\n"
            f"{evidence_context}\n"
            f"Scoring results: Affirmative={scores['Affirmative']}, Negative={scores['Negative']}\n"
            f"Final verdict: {verdict}\n\n"
            "Please provide your summary based on all the above information."
        )

        summary = self._ask(summary_judge.name, summary_prompt)
        return summary

    def _determine_verdict(self, scores: Dict[str, int]) -> str:
        """根据双方总分大小决定最终判决 REAL / FAKE / UNCERTAIN。"""
        if scores["Affirmative"] > scores["Negative"]:
            return "REAL"
        elif scores["Negative"] > scores["Affirmative"]:
            return "FAKE"
        else:
            return "UNCERTAIN"

    # ==================================================================
    # 结果持久化
    # ==================================================================
    def _save(self, news_text: str, summary: str, scores: Dict[str, int], verdict: str):
        """保存辩论结果（JSON 或文本格式）。SAVE_DIR 为相对路径，基于当前工作目录解析。"""
        os.makedirs(SAVE_DIR, exist_ok=True)
        timestamp = time.strftime("%Y%m%d%H%M%S")
        out = Path(SAVE_DIR) / f"{self.news_stem}_{timestamp}.{SAVE_FMT.lower()}"
        if SAVE_FMT.lower() == "json":
            self._save_json(out, news_text, summary, scores, verdict)
        else:
            self._save_text(out, news_text, summary, scores, verdict)
        logger.info("Saved to %s", out)

    def _save_json(self, path: Path, news_text: str, summary: str,
                   scores: Dict[str, int], verdict: str):
        """将辩论结果保存为结构化的 JSON 文件。"""
        data = {
            "news_text": news_text,
            "domain": self.domain,
            "profiles": self.profiles,
            "evidence_data": self.evidence_data if ENABLE_EVIDENCE else None,
            "adaptive_retrieval": {
                "enabled": ADAPTIVE_RETRIEVAL,
                "log": self._reformulation_log,
                "final_queries": dict(self._current_query),
                "reformulations_used": dict(self._reformulation_count),
            },
            "summary": summary,
            "scores": scores,
            "verdict": verdict,
            "transcript": self.transcript
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")

    def _save_text(self, path: Path, news_text: str, summary: str,
                   scores: Dict[str, int], verdict: str):
        """将辩论结果保存为可读性更好的纯文本文件。"""
        with path.open("w", encoding="utf8") as f:
            f.write(f"Verdict: {verdict}\nScores: {scores}\nDomain: {self.domain}\n\n")
            f.write("Profiles:\n")
            for r, p in self.profiles.items():
                f.write(f"{r}: {p}\n")

            if self.evidence_data and ENABLE_EVIDENCE:
                f.write(f"\n=== EVIDENCE ===\n")
                f.write(f"Keywords: {self.evidence_data['keywords']}\n")
                f.write(f"Total evidence: {len(self.evidence_data['evidence'])}\n")
                f.write(f"Affirmative favorable: {len(self.affirmative_evidence['evidence'])}\n")
                f.write(f"Negative favorable: {len(self.negative_evidence['evidence'])}\n\n")

                for kw, info in self.evidence_data['evidence'].items():
                    f.write(f"{kw} [{info.get('stance', 'NEUTRAL')}]: {info['title']}\n")
                    f.write(f"{info['extract'][:200]}...\n\n")

            f.write(f"\n=== NEWS ===\n{news_text}\n\n=== SUMMARY ===\n{summary}\n\n"
                    "=== TRANSCRIPT ===\n")
            for line in self.transcript:
                f.write(f"{line['speaker']}: {line['text']}\n\n")

    @staticmethod
    def _extract(text: str, side: str) -> int:
        """
        从法官的输出中提取某一方的得分。
        支持 JSON 格式和 "Affirmative: 5" 这样的简单格式。

        健壮性增强：
        - 正则改用 \\d+ 而非 \\d，支持多位数（虽然 7 分制下不应出现）；
          这样如果模型偶发输出错误格式（比如把 7 维度合并成 35），
          仍能完整捕获数字而非被截断成 1 位。
        - 解析失败时返回 0，调用方会得到 (0, 0) 这一维度，整体仍能产出
          verdict（避免单条评委格式异常拖垮整个流水线）。
        """
        # 优先尝试 JSON 格式（评委被要求的标准输出）
        try:
            block = re.search(r"\{.*?\}", text, re.S)
            if block:
                data = json.loads(block.group(0))
                return int(data.get(side, 0))
        except Exception:
            pass

        # 回退：在自由格式文本中匹配 "Affirmative: 5" / "Negative=2" / "A: 4" 等
        abbr = side[0]
        m = re.search(fr"(?:{side}|{abbr})\s*[:=]\s*\[?\s*(\d+)", text, re.I)
        return int(m.group(1)) if m else 0

    # ==================================================================
    # 公开入口：运行一场完整辩论
    # ==================================================================
    def run(self, *, news_text: str, news_path: Path):
        """
        执行完整的 RADAR：Retrieval-Augmented Debate with Adaptive Reasoning 流程。

        步骤：
        1. 检测新闻领域，生成角色画像。
        2. 若有需要，在 Opening 阶段收集证据。
        3. 依次进行各辩论阶段。
        4. 进入评判阶段并保存结果。
        """
        assert news_text, "news_text cannot be empty"
        self.news_stem = news_path.stem

        self._setup_domain_context(news_text)
        logger.info("=== RADAR | Domain: %s ===", self.domain)

        if EVIDENCE_PHASE == "Opening" and ENABLE_EVIDENCE:
            self._gather_evidence(news_text)

        self._run_debate_phases(news_text)
        self._judge(news_text)