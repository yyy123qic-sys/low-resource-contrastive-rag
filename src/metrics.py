"""评测指标计算模块。

提供多语言归一化、分词以及以下核心指标实现：
- 检索指标：Recall@1, Recall@3, Recall@5, MRR（平均倒数排名）
- 生成指标：Exact Match / Accuracy, Token F1, Hallucination Rate（幻觉率）
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


_PUNCT_TABLE = str.maketrans("", "", string.punctuation + "。，、；：？！“”‘’（）【】《》—…")


def normalize_text(text: str) -> str:
    """多语言文本归一化：Unicode NFKC、转小写、去标点与多余空白。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate(_PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_multilingual(text: str) -> List[str]:
    """脚本感知的多语言分词器（兼容空格分词语言与中日韩/泰语等连续脚本）。"""
    normalized = normalize_text(text)
    if not normalized:
        return []
    tokens: List[str] = []
    for chunk in normalized.split(" "):
        if not chunk:
            continue
        # 对含 CJK 字符的片段进行单字切分，其余按词保留
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in chunk)
        if has_cjk:
            buf = ""
            for ch in chunk:
                if "\u4e00" <= ch <= "\u9fff":
                    if buf:
                        tokens.append(buf)
                        buf = ""
                    tokens.append(ch)
                else:
                    buf += ch
            if buf:
                tokens.append(buf)
        else:
            tokens.append(chunk)
    return tokens


def compute_exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    """判断归一化后的参考答案是否与预测完全匹配。"""
    pred_norm = normalize_text(prediction)
    if not pred_norm:
        return 0.0
    for ans in gold_answers:
        if pred_norm == normalize_text(ans):
            return 1.0
    return 0.0


def compute_accuracy(prediction: str, gold_answers: Sequence[str]) -> float:
    """回答准确率（包含式匹配）：预测准确包含任意参考答案要点则记为 1.0。

    适用于长句生成式 RAG 问答场景（避免长句解释导致 EM 过低）。
    """
    pred_norm = normalize_text(prediction)
    if not pred_norm:
        return 0.0
    for ans in gold_answers:
        ans_norm = normalize_text(ans)
        if not ans_norm:
            continue
        if ans_norm in pred_norm or pred_norm in ans_norm:
            return 1.0
    return 0.0


def compute_token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """计算预测与参考答案集合的最大 Token F1 分数。"""
    pred_tokens = tokenize_multilingual(prediction)
    if not pred_tokens or not gold_answers:
        return 0.0
    pred_counter = Counter(pred_tokens)
    best_f1 = 0.0
    for ans in gold_answers:
        gold_tokens = tokenize_multilingual(ans)
        if not gold_tokens:
            continue
        gold_counter = Counter(gold_tokens)
        common = sum((pred_counter & gold_counter).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(gold_tokens)
        f1 = 2.0 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


def compute_hallucination_flag(
    prediction: str,
    gold_answers: Sequence[str],
    gold_context: str = "",
    retrieved_contexts: Optional[Sequence[str]] = None,
    f1_threshold: float = 0.35,
    support_threshold: float = 0.40,
) -> bool:
    """判定单条生成结果是否存在幻觉。

    判定准则（任一命中即判为幻觉）：
    1. 未命中核心参考答案要点（Accuracy=0 且 F1 < `f1_threshold`）；
    2. 预测中出现的数字/年份与标准证据 `gold_context` 明显冲突（无依据数字）；
    3. 若提供检索上下文，预测与所有检索证据的词法支撑度低于 `support_threshold`。
    """
    pred_norm = normalize_text(prediction)
    if not pred_norm:
        return True

    acc = compute_accuracy(prediction, gold_answers)
    f1 = compute_token_f1(prediction, gold_answers)

    # 检测与标准事实上下文矛盾的数字/年份幻觉
    pred_nums = set(re.findall(r"\d+(?:\.\d+)?", prediction))
    if pred_nums and gold_context:
        gold_nums = set(re.findall(r"\d+(?:\.\d+)?", gold_context))
        if pred_nums - gold_nums:
            return True

    # 未命中答案且 F1 过低 -> 幻觉/答非所问
    if acc < 1.0 and f1 < f1_threshold:
        return True

    # 若存在检索证据，检验预测在证据中的词法支撑率
    if retrieved_contexts:
        pred_tokens = set(tokenize_multilingual(prediction))
        ev_tokens = set(tokenize_multilingual(" ".join(retrieved_contexts)))
        if pred_tokens:
            support = len(pred_tokens & ev_tokens) / len(pred_tokens)
            if support < support_threshold and acc < 1.0:
                return True

    return False


def compute_retrieval_metrics(
    ranked_doc_ids: Sequence[Sequence[str]],
    gold_doc_ids: Sequence[str],
    ks: Iterable[int] = (1, 3, 5),
) -> Dict[str, float]:
    """计算批量检索的 Recall@K 与 MRR。"""
    n = len(gold_doc_ids)
    k_list = sorted(set(int(k) for k in ks))
    if n == 0:
        out = {f"recall@{k}": 0.0 for k in k_list}
        out["mrr"] = 0.0
        return out

    hits: Dict[int, float] = {k: 0.0 for k in k_list}
    rr_sum = 0.0

    for retrieved, gold_id in zip(ranked_doc_ids, gold_doc_ids):
        for k in k_list:
            if gold_id in retrieved[:k]:
                hits[k] += 1.0
        if gold_id in retrieved:
            rank = retrieved.index(gold_id) + 1
            rr_sum += 1.0 / rank

    metrics = {f"recall@{k}": hits[k] / n for k in k_list}
    metrics["mrr"] = rr_sum / n
    return metrics


def aggregate_experiment_metrics(
    records: Sequence[Mapping[str, object]],
    ks: Iterable[int] = (1, 3, 5),
    has_retrieval: bool = True,
) -> Dict[str, float]:
    """从单组实验的逐样本记录列表聚合生成汇总指标字典。"""
    n = len(records)
    if n == 0:
        return {}

    acc_sum = 0.0
    em_sum = 0.0
    f1_sum = 0.0
    hall_sum = 0.0
    consistency_vals: List[float] = []
    filtered_noise_sum = 0
    revised_sum = 0
    corrected_sum = 0
    ranked_ids: List[List[str]] = []
    gold_ids: List[str] = []

    for rec in records:
        acc_sum += float(rec.get("accuracy", 0.0))
        em_sum += float(rec.get("exact_match", 0.0))
        f1_sum += float(rec.get("f1", 0.0))
        hall_sum += 1.0 if bool(rec.get("is_hallucination", False)) else 0.0
        if rec.get("consistency_score") is not None:
            consistency_vals.append(float(rec["consistency_score"]))
        filtered_noise_sum += int(rec.get("filtered_noise_count", 0))
        if bool(rec.get("revision_triggered", False)):
            revised_sum += 1
        if bool(rec.get("was_corrected", False)):
            corrected_sum += 1
        if has_retrieval:
            ranked_ids.append(list(rec.get("retrieved_doc_ids", [])))  # type: ignore[arg-type]
            gold_ids.append(str(rec.get("gold_doc_id", "")))

    summary: Dict[str, float] = {
        "num_samples": float(n),
        "hallucination_rate": hall_sum / n,
        "accuracy": acc_sum / n,
        "exact_match": em_sum / n,
        "f1": f1_sum / n,
        "avg_consistency": (sum(consistency_vals) / len(consistency_vals)) if consistency_vals else 0.0,
        "avg_filtered_noise": filtered_noise_sum / n,
        "revision_rate": revised_sum / n,
        "correction_rate": corrected_sum / n,
    }

    if has_retrieval:
        summary.update(compute_retrieval_metrics(ranked_ids, gold_ids, ks=ks))
    else:
        for k in sorted(set(int(k) for k in ks)):
            summary[f"recall@{k}"] = 0.0
        summary["mrr"] = 0.0

    return summary
