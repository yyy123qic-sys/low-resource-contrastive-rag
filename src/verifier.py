"""事实一致性校验与幻觉修正分支模块。

包含：
1. `FactualConsistencyContrastiveLoss`：结合 InfoNCE 语义对齐与 Margin Ranking
   间隔损失的事实一致性对比损失，用于拉近检索证据与忠实回答、推远幻觉回答；
2. `FactualConsistencyVerifier`：综合双语语义相似度与词法/数值/实体蕴含得分评估
   回答事实一致性，低于阈值时构造结构化幻觉提示并驱动 LLM 迭代修正输出。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoder import BilingualContrastiveEncoder
from src.generator import BaseLLMGenerator
from src.metrics import tokenize_multilingual


class FactualConsistencyContrastiveLoss(nn.Module):
    """事实一致性对比损失（InfoNCE + Margin Ranking）。

    给定检索证据嵌入 `evidence_embs`、忠实回答嵌入 `factual_embs` 与
    幻觉回答嵌入 `hallucinated_embs`：
    - InfoNCE 项强化证据与忠实回答之间的相对匹配概率；
    - Margin Ranking 项显式要求 `sim(e, y_pos) >= sim(e, y_neg) + margin`。
    """

    def __init__(self, margin: float = 0.25, temperature: float = 0.1) -> None:
        super().__init__()
        self.margin = margin
        self.temperature = temperature

    def forward(
        self,
        evidence_embs: torch.Tensor,
        factual_embs: torch.Tensor,
        hallucinated_embs: torch.Tensor,
    ) -> torch.Tensor:
        if evidence_embs.shape != factual_embs.shape or evidence_embs.shape != hallucinated_embs.shape:
            raise ValueError(
                "evidence_embs, factual_embs, hallucinated_embs 必须具有相同形状 [B, D]"
            )
        e = F.normalize(evidence_embs, p=2, dim=-1)
        pos = F.normalize(factual_embs, p=2, dim=-1)
        neg = F.normalize(hallucinated_embs, p=2, dim=-1)

        sim_pos = torch.sum(e * pos, dim=-1)
        sim_neg = torch.sum(e * neg, dim=-1)

        # 二元对比 InfoNCE：正样本得分 vs 幻觉负样本得分
        logits = torch.stack([sim_pos, sim_neg], dim=-1) / self.temperature
        labels = torch.zeros(e.size(0), dtype=torch.long, device=e.device)
        infonce_term = F.cross_entropy(logits, labels)

        # Margin Ranking 惩罚项：确保正负样本之间保持清晰事实边界
        margin_term = F.relu(self.margin - (sim_pos - sim_neg)).mean()
        return infonce_term + margin_term


@dataclass
class VerificationResult:
    """单条回答的事实一致性校验与修正结果。"""

    is_consistent: bool
    consistency_score: float
    initial_consistency_score: float
    semantic_score: float
    lexical_entailment_score: float
    unsupported_claims: List[str] = field(default_factory=list)
    hallucination_prompt: str = ""
    corrected_answer: str = ""
    revision_triggered: bool = False
    was_corrected: bool = False
    correction_rounds: int = 0


_DIGIT_TRANSLATION = str.maketrans(
    "০১২৩৪৫৬৭৮৯"  # Bengali
    "౦౧౨౩౪౫౬౭౮౯"  # Telugu
    "०१२३४५६७८९"  # Devanagari
    "٠١٢٣٤٥٦٧٨٩"  # Arabic-Indic
    "๐๑๒๓๔๕๖๗๘๙",  # Thai
    "0123456789" * 5,
)

_ENTITY_STOPWORDS: Set[str] = {
    "The", "This", "That", "These", "Those", "According", "Based", "Answer",
    "Evidence", "Doc", "Yes", "No", "In", "On", "At", "From", "It", "Its",
    "He", "She", "They", "We", "There", "Here", "When", "Where", "What",
    "Who", "Which", "After", "Before", "During", "Since", "About", "Around",
}


_STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of", "to", "for",
    "and", "or", "by", "from", "with", "as", "it", "its", "this", "that", "be", "has",
    "have", "had", "been", "which", "who", "what", "when", "where", "also", "about",
    "according", "evidence", "based", "answer", "likely", "probably", "approximately",
    "known", "roughly", "around", "city", "year",
}


class FactualConsistencyVerifier:
    """生成回答事实一致性校验器与多轮修正引导器。"""

    def __init__(
        self,
        encoder: BilingualContrastiveEncoder,
        consistency_threshold: float = 0.62,
        semantic_weight: float = 0.45,
        lexical_weight: float = 0.55,
        margin: float = 0.25,
        temperature: float = 0.1,
        max_correction_rounds: int = 2,
    ) -> None:
        self.encoder = encoder
        self.consistency_threshold = consistency_threshold
        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight
        self.max_correction_rounds = max(1, max_correction_rounds)
        self.contrastive_loss = FactualConsistencyContrastiveLoss(
            margin=margin,
            temperature=temperature,
        )

    @staticmethod
    def _extract_numbers(text: str) -> Set[str]:
        normalized = text.translate(_DIGIT_TRANSLATION)
        return set(re.findall(r"\d+(?:\.\d+)?", normalized))

    @staticmethod
    def _extract_entities(text: str) -> Set[str]:
        """提取拉丁文字首字母大写专有名词实体（排除常见句首虚词）。"""
        candidates = re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", text)
        return {c for c in candidates if c not in _ENTITY_STOPWORDS}

    @staticmethod
    def _extract_content_tokens(text: str) -> Set[str]:
        normalized = text.translate(_DIGIT_TRANSLATION)
        return {
            tok for tok in tokenize_multilingual(normalized)
            if len(tok) >= 2 and tok not in _STOPWORDS
        }

    @staticmethod
    def _split_claims(answer: str) -> List[str]:
        parts = re.split(r"[。！？!?；;\n]+|(?<=\.)\s+", answer.strip())
        return [p.strip() for p in parts if p.strip()]

    def _compute_semantic_score(self, answer: str, contexts: Sequence[str]) -> float:
        if not answer.strip() or not contexts:
            return 0.0
        self.encoder.projection.eval()
        ans_emb = self.encoder.encode_queries([answer], with_grad=False)
        ctx_embs = self.encoder.encode_documents(list(contexts), with_grad=False)
        sims = self.encoder.similarity_matrix(ans_emb, ctx_embs).squeeze(0)
        # 直接将余弦相似度裁剪至 [0, 1]，避免虚高分掩盖幻觉
        max_sim = float(torch.max(sims).item())
        return max(0.0, min(1.0, max_sim))

    def _compute_lexical_entailment(
        self,
        answer: str,
        contexts: Sequence[str],
    ) -> Tuple[float, List[str]]:
        if not answer.strip() or not contexts:
            return 0.0, [answer.strip()] if answer.strip() else []

        evidence_text = " ".join(contexts)
        ev_tokens = self._extract_content_tokens(evidence_text)
        ev_numbers = self._extract_numbers(evidence_text)
        ev_lower = evidence_text.lower()

        ans_tokens = self._extract_content_tokens(answer)
        ans_numbers = self._extract_numbers(answer)
        ans_entities = self._extract_entities(answer)

        unsupported_claims: List[str] = []

        # 1. 词法实词覆盖率
        token_overlap = (len(ans_tokens & ev_tokens) / len(ans_tokens)) if ans_tokens else 0.0

        # 2. 数字与年份核验（已兼容孟加拉/泰卢固/阿拉伯/泰文数字）
        ungrounded_numbers = ans_numbers - ev_numbers
        number_penalty = min(0.70, 0.35 * len(ungrounded_numbers)) if ungrounded_numbers else 0.0

        # 3. 专有名词实体核验（捕获跨实体替换型幻觉）
        ungrounded_entities = {ent for ent in ans_entities if ent.lower() not in ev_lower}
        entity_penalty = min(0.55, 0.28 * len(ungrounded_entities)) if ungrounded_entities else 0.0

        # 4. 逐句定位缺乏证据支持的陈述
        for claim in self._split_claims(answer):
            c_tokens = self._extract_content_tokens(claim)
            c_nums = self._extract_numbers(claim)
            c_ents = {ent for ent in self._extract_entities(claim) if ent.lower() not in ev_lower}
            num_bad = c_nums - ev_numbers
            c_overlap = (len(c_tokens & ev_tokens) / len(c_tokens)) if c_tokens else 0.0
            if num_bad or c_ents or (c_tokens and c_overlap < 0.50):
                unsupported_claims.append(claim)

        # 5. 检测常见不确定/臆测修饰词
        speculative_hits = sum(
            1 for cue in ("possibly", "probably", "rumor", "unconfirmed", "maybe", "猜测", "可能", "据说")
            if cue in answer.lower()
        )
        spec_penalty = min(0.3, 0.15 * speculative_hits)

        entailment_score = max(0.0, min(1.0, token_overlap - number_penalty - entity_penalty - spec_penalty))
        if ungrounded_numbers:
            unsupported_claims.append(f"未经证据证实的数字/年份: {', '.join(sorted(ungrounded_numbers))}")
        if ungrounded_entities:
            unsupported_claims.append(f"未经证据证实的实体: {', '.join(sorted(ungrounded_entities))}")
        return entailment_score, unsupported_claims

    def score_answer(
        self,
        answer: str,
        contexts: Sequence[str],
    ) -> Tuple[float, float, float, List[str]]:
        """返回 `(consistency_score, semantic_score, lexical_entailment_score, unsupported_claims)`。"""
        semantic_score = self._compute_semantic_score(answer, contexts)
        lexical_score, unsupported = self._compute_lexical_entailment(answer, contexts)
        combined = self.semantic_weight * semantic_score + self.lexical_weight * lexical_score

        evidence_text = " ".join(contexts)
        has_bad_num = bool(self._extract_numbers(answer) - self._extract_numbers(evidence_text))
        has_bad_ent = any(
            ent.lower() not in evidence_text.lower() for ent in self._extract_entities(answer)
        )
        # 若存在与证据冲突的数字/年份或无依据专有名词实体，强制压低得分以稳定触发修正
        if has_bad_num:
            combined = min(combined, max(0.0, self.consistency_threshold - 0.18))
        elif has_bad_ent:
            combined = min(combined, max(0.0, self.consistency_threshold - 0.10))

        combined = max(0.0, min(1.0, combined))
        return combined, semantic_score, lexical_score, unsupported

    @staticmethod
    def build_hallucination_feedback_prompt(
        question: str,
        draft_answer: str,
        contexts: Sequence[str],
        unsupported_claims: Sequence[str],
        consistency_score: float,
    ) -> str:
        """构建紧凑且适配 Qwen2.5-3B / 云端 LLM 的结构化幻觉校验修正提示。"""
        evidence_block = "\n".join(f"[证据 {i + 1}] {ctx}" for i, ctx in enumerate(contexts))
        issues_block = (
            "\n".join(f"- {claim}" for claim in unsupported_claims[:5])
            if unsupported_claims
            else "- 回答与检索证据之间的语义或事实覆盖度不足。"
        )
        return (
            "### 事实一致性校验警告（检测到潜在幻觉）\n"
            f"当前一致度得分：{consistency_score:.3f}（低于阈值）。请严格依据下列可信证据重写回答，"
            "删除所有未被证据明确支持的年份、数字、实体或推断。\n\n"
            f"【原始问题】\n{question}\n\n"
            f"【待修正草稿】\n{draft_answer}\n\n"
            f"【疑似无依据/冲突陈述】\n{issues_block}\n\n"
            f"【可信检索证据】\n{evidence_block}\n\n"
            "【修正要求】\n"
            "1. 仅使用上述证据中明确出现的事实、实体与数字；\n"
            "2. 使用与原始问题相同的语言，输出 1 句简洁、直接的最终答案；\n"
            "3. 不要输出解释过程、警告语或额外寒暄。"
        )

    def verify_and_correct(
        self,
        question: str,
        draft_answer: str,
        contexts: Sequence[str],
        generator: Optional[BaseLLMGenerator] = None,
    ) -> VerificationResult:
        """执行事实一致性校验；若低于阈值且提供了生成器，则触发结构化修正循环。"""
        best_answer = draft_answer.strip()
        initial_score, initial_sem, initial_lex, initial_unsupported = self.score_answer(best_answer, contexts)
        best_score = initial_score
        best_sem = initial_sem
        best_lex = initial_lex
        best_unsupported = initial_unsupported

        if best_score >= self.consistency_threshold or generator is None or not contexts:
            return VerificationResult(
                is_consistent=best_score >= self.consistency_threshold,
                consistency_score=best_score,
                initial_consistency_score=initial_score,
                semantic_score=best_sem,
                lexical_entailment_score=best_lex,
                unsupported_claims=best_unsupported,
                hallucination_prompt="",
                corrected_answer=best_answer,
                revision_triggered=False,
                was_corrected=False,
                correction_rounds=0,
            )

        current_answer = best_answer
        current_score = best_score
        current_unsupported = best_unsupported
        last_prompt = ""
        rounds_run = 0
        was_corrected = False
        revision_triggered = True

        for r in range(1, self.max_correction_rounds + 1):
            rounds_run = r
            prompt = self.build_hallucination_feedback_prompt(
                question=question,
                draft_answer=current_answer,
                contexts=contexts,
                unsupported_claims=current_unsupported,
                consistency_score=current_score,
            )
            last_prompt = prompt
            candidate = generator.generate_correction(
                hallucination_prompt=prompt,
                question=question,
                contexts=contexts,
            ).strip()
            if not candidate:
                break

            cand_score, cand_sem, cand_lex, cand_unsupported = self.score_answer(candidate, contexts)
            if cand_score > best_score:
                best_answer = candidate
                best_score = cand_score
                best_sem = cand_sem
                best_lex = cand_lex
                best_unsupported = cand_unsupported
                was_corrected = True

            current_answer = candidate
            current_score = cand_score
            current_unsupported = cand_unsupported
            if best_score >= self.consistency_threshold:
                break

        return VerificationResult(
            is_consistent=best_score >= self.consistency_threshold,
            consistency_score=best_score,
            initial_consistency_score=initial_score,
            semantic_score=best_sem,
            lexical_entailment_score=best_lex,
            unsupported_claims=best_unsupported,
            hallucination_prompt=last_prompt,
            corrected_answer=best_answer,
            revision_triggered=revision_triggered,
            was_corrected=was_corrected,
            correction_rounds=rounds_run,
        )
