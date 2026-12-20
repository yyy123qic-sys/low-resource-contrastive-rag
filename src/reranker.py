"""对比式重排与噪声文档过滤模块。

包含：
1. 正负样本对构造（gold 正样本 + 注入噪声/硬负样本）；
2. InfoNCE 对比损失函数（支持 batch 内负样本 + 显式困难负样本）；
3. `ContrastiveReranker`：训练共享语义空间投影头、检索候选集、执行相似度重排与阈值过滤；
4. `MonolingualBaselineRetriever`：普通单语 RAG 基线检索器（基于表面词面/TF-IDF 重合）。
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import Document, QASample
from src.encoder import BilingualContrastiveEncoder
from src.metrics import tokenize_multilingual


@dataclass
class ContrastiveSample:
    """对比式重排训练样本三元组：(Query, 正样本相关文档, 负样本噪声文档列表)。"""

    query: str
    positive_doc: str
    negative_docs: List[str]


def build_contrastive_pairs(
    samples: Sequence[QASample],
    doc_map: Dict[str, Document],
    corpus: Sequence[Document],
    num_negatives: int = 4,
    seed: int = 42,
) -> List[ContrastiveSample]:
    """为每条问答样本构造对比训练三元组，优先采样注入噪声文档与同库其他文档。"""
    rng = random.Random(seed)
    noise_docs = [doc for doc in corpus if doc.is_noise]
    clean_docs = [doc for doc in corpus if not doc.is_noise]

    pairs: List[ContrastiveSample] = []
    for sample in samples:
        gold_doc = doc_map.get(sample.gold_doc_id)
        pos_text = gold_doc.text if gold_doc is not None else sample.gold_context

        neg_pool_noise = [d.text for d in noise_docs if d.doc_id != sample.gold_doc_id]
        neg_pool_other = [d.text for d in clean_docs if d.doc_id != sample.gold_doc_id]
        rng.shuffle(neg_pool_noise)
        rng.shuffle(neg_pool_other)

        # 均衡混合噪声负样本与跨主题困难负样本
        half_noise = max(1, num_negatives // 2) if neg_pool_noise else 0
        chosen = neg_pool_noise[:half_noise]
        remaining_slots = max(0, num_negatives - len(chosen))
        chosen.extend(neg_pool_other[:remaining_slots])
        if len(chosen) < num_negatives and len(neg_pool_noise) > half_noise:
            chosen.extend(neg_pool_noise[half_noise : half_noise + (num_negatives - len(chosen))])

        # 兜底：若语料库极端小，循环补齐以维持固定负样本数
        fallback_pool = neg_pool_noise + neg_pool_other
        while len(chosen) < num_negatives and fallback_pool:
            chosen.append(fallback_pool[rng.randrange(len(fallback_pool))])

        if chosen:
            pairs.append(
                ContrastiveSample(
                    query=sample.question,
                    positive_doc=pos_text,
                    negative_docs=chosen[:num_negatives],
                )
            )
    return pairs


class InfoNCELoss(nn.Module):
    """温度缩放 InfoNCE 对比损失。

    支持两种调用方式：
    - 仅 batch 内负样本：`forward(query_embs, pos_embs)`
    - batch 内负样本 + 显式困难负样本：`forward(query_embs, pos_embs, neg_embs)`
      其中 `neg_embs` 形状为 `[B, K, D]`。
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature 必须为正数，当前值: {temperature}")
        self.temperature = temperature

    def forward(
        self,
        query_embs: torch.Tensor,
        pos_embs: torch.Tensor,
        neg_embs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if query_embs.ndim != 2 or pos_embs.ndim != 2:
            raise ValueError("query_embs 与 pos_embs 必须是二维张量 [B, D]")
        if query_embs.shape != pos_embs.shape:
            raise ValueError(f"query_embs {query_embs.shape} 与 pos_embs {pos_embs.shape} 形状不匹配")

        q = F.normalize(query_embs, p=2, dim=-1)
        p = F.normalize(pos_embs, p=2, dim=-1)
        batch_size = q.size(0)

        # batch 内相似度矩阵 [B, B]，对角线为正样本得分
        in_batch_logits = torch.matmul(q, p.transpose(0, 1)) / self.temperature
        labels = torch.arange(batch_size, device=q.device, dtype=torch.long)

        if neg_embs is None:
            return F.cross_entropy(in_batch_logits, labels)

        if neg_embs.ndim != 3 or neg_embs.size(0) != batch_size or neg_embs.size(2) != q.size(1):
            raise ValueError(
                f"neg_embs 形状必须为 [B={batch_size}, K, D={q.size(1)}]，当前为 {tuple(neg_embs.shape)}"
            )
        n = F.normalize(neg_embs, p=2, dim=-1)
        # 显式负样本得分 [B, K]
        hard_neg_logits = torch.bmm(n, q.unsqueeze(-1)).squeeze(-1) / self.temperature
        all_logits = torch.cat([in_batch_logits, hard_neg_logits], dim=1)
        return F.cross_entropy(all_logits, labels)


class ContrastiveReranker:
    """基于双语对比编码器与 InfoNCE 损失的重排与低质量噪声过滤模块。"""

    def __init__(
        self,
        encoder: BilingualContrastiveEncoder,
        temperature: float = 0.07,
        score_threshold: float = 0.35,
        min_keep: int = 1,
    ) -> None:
        self.encoder = encoder
        self.criterion = InfoNCELoss(temperature=temperature)
        self.score_threshold = score_threshold
        self.min_keep = max(1, min_keep)
        self._cached_corpus_key: Optional[Tuple[str, ...]] = None
        self._cached_corpus_embs: Optional[torch.Tensor] = None

    def invalidate_cache(self) -> None:
        """在投影头权重更新或知识库变化后清空文档向量缓存。"""
        self._cached_corpus_key = None
        self._cached_corpus_embs = None

    def train_contrastive(
        self,
        contrastive_samples: Sequence[ContrastiveSample],
        epochs: int = 6,
        lr: float = 3e-3,
        batch_size: int = 8,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> List[float]:
        """使用 InfoNCE 损失微调编码器投影层，返回每个 epoch 的平均损失。"""
        if not contrastive_samples:
            return []

        torch.manual_seed(seed)
        rng = random.Random(seed)
        trainable_params = [p for p in self.encoder.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("编码器没有可训练参数，请确认投影层未冻结。")

        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        # 预计算骨干表示（backbone 冻结时可显著加快对比训练速度）
        can_cache_backbone = self.encoder.backend == "lightweight" or self.encoder.freeze_backbone
        cached_q: Optional[torch.Tensor] = None
        cached_p: Optional[torch.Tensor] = None
        cached_n: List[torch.Tensor] = []

        if can_cache_backbone:
            q_texts = [s.query for s in contrastive_samples]
            p_texts = [s.positive_doc for s in contrastive_samples]
            q_prefix = "query: " if self.encoder.backend == "hf" else ""
            d_prefix = "passage: " if self.encoder.backend == "hf" else ""
            with torch.no_grad():
                cached_q = self.encoder.encode_backbone(q_texts, prefix=q_prefix)
                cached_p = self.encoder.encode_backbone(p_texts, prefix=d_prefix)
                for s in contrastive_samples:
                    cached_n.append(self.encoder.encode_backbone(s.negative_docs, prefix=d_prefix))

        self.encoder.projection.train()
        epoch_losses: List[float] = []
        indices = list(range(len(contrastive_samples)))

        for _ in range(epochs):
            rng.shuffle(indices)
            running_loss = 0.0
            num_batches = 0

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                optimizer.zero_grad()

                if can_cache_backbone and cached_q is not None and cached_p is not None:
                    q_emb = self.encoder.project(cached_q[batch_idx])
                    p_emb = self.encoder.project(cached_p[batch_idx])
                    neg_backbone = torch.stack([cached_n[i] for i in batch_idx], dim=0)
                    bsz, num_neg, in_dim = neg_backbone.shape
                    n_emb = self.encoder.project(neg_backbone.view(bsz * num_neg, in_dim)).view(bsz, num_neg, -1)
                else:
                    q_texts = [contrastive_samples[i].query for i in batch_idx]
                    p_texts = [contrastive_samples[i].positive_doc for i in batch_idx]
                    flat_n_texts = [t for i in batch_idx for t in contrastive_samples[i].negative_docs]
                    num_neg = len(contrastive_samples[batch_idx[0]].negative_docs)
                    q_emb = self.encoder.encode_queries(q_texts, with_grad=True)
                    p_emb = self.encoder.encode_documents(p_texts, with_grad=True)
                    n_emb = self.encoder.encode_documents(flat_n_texts, with_grad=True).view(len(batch_idx), num_neg, -1)

                loss = self.criterion(q_emb, p_emb, n_emb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                optimizer.step()

                running_loss += float(loss.item())
                num_batches += 1

            epoch_losses.append(running_loss / max(1, num_batches))

        self.encoder.projection.eval()
        self.invalidate_cache()
        return epoch_losses

    def _get_corpus_embeddings(self, corpus: Sequence[Document]) -> torch.Tensor:
        corpus_key = tuple(doc.doc_id for doc in corpus)
        if self._cached_corpus_key == corpus_key and self._cached_corpus_embs is not None:
            return self._cached_corpus_embs
        texts = [doc.text for doc in corpus]
        embs = self.encoder.encode_documents(texts, with_grad=False)
        self._cached_corpus_key = corpus_key
        self._cached_corpus_embs = embs
        return embs

    def retrieve_candidates(
        self,
        query: str,
        corpus: Sequence[Document],
        top_k: int = 12,
    ) -> List[Tuple[Document, float]]:
        """从整个知识库中粗排召回 Top-K 候选文档及其余弦相似度得分。"""
        if not corpus:
            return []
        self.encoder.projection.eval()
        corpus_embs = self._get_corpus_embeddings(corpus)
        query_emb = self.encoder.encode_queries([query], with_grad=False)
        scores = self.encoder.similarity_matrix(query_emb, corpus_embs).squeeze(0).cpu().tolist()
        scored = sorted(zip(corpus, scores), key=lambda x: x[1], reverse=True)
        return [(doc, float(score)) for doc, score in scored[:top_k]]

    def rerank_and_filter(
        self,
        query: str,
        candidates: Sequence[Document],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        min_keep: Optional[int] = None,
    ) -> Tuple[List[Tuple[Document, float]], List[Tuple[Document, float]]]:
        """对候选文档执行对比式精排，并过滤低相似度噪声文档。

        返回：`(kept_docs_with_scores, filtered_docs_with_scores)`。
        """
        if not candidates:
            return [], []

        threshold = self.score_threshold if score_threshold is None else score_threshold
        keep_at_least = self.min_keep if min_keep is None else max(1, min_keep)

        self.encoder.projection.eval()
        query_emb = self.encoder.encode_queries([query], with_grad=False)
        doc_embs = self.encoder.encode_documents([doc.text for doc in candidates], with_grad=False)
        scores = self.encoder.similarity_matrix(query_emb, doc_embs).squeeze(0).cpu().tolist()
        ranked = sorted(
            [(doc, float(score)) for doc, score in zip(candidates, scores)],
            key=lambda x: x[1],
            reverse=True,
        )

        kept: List[Tuple[Document, float]] = []
        filtered: List[Tuple[Document, float]] = []
        for idx, (doc, score) in enumerate(ranked):
            if idx < top_k and (score >= threshold or idx < keep_at_least):
                kept.append((doc, score))
            else:
                filtered.append((doc, score))
        return kept, filtered


class MonolingualBaselineRetriever:
    """普通单语 RAG 基线检索器（TF-IDF 词面匹配，无跨语言投影与噪声过滤）。

    该基线忠实反映传统单语词法检索在跨语言/低资源查询场景下容易被噪声文档干扰的局限性。
    """

    def __init__(self, corpus: Sequence[Document]) -> None:
        self.corpus = list(corpus)
        self.doc_tokens = [tokenize_multilingual(doc.text) for doc in self.corpus]
        self.doc_tfs = [Counter(tokens) for tokens in self.doc_tokens]
        self.idf = self._compute_idf(self.doc_tokens)

    @staticmethod
    def _compute_idf(tokenized_docs: Sequence[Sequence[str]]) -> Dict[str, float]:
        n_docs = len(tokenized_docs)
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            for tok in set(tokens):
                df[tok] += 1
        return {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}

    def _tfidf_vector(self, tokens: Sequence[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        vec = {tok: (1.0 + math.log(cnt)) * self.idf.get(tok, 1.0) for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        q_tokens = tokenize_multilingual(query)
        q_vec = self._tfidf_vector(q_tokens)
        q_set = set(q_tokens)

        scored: List[Tuple[Document, float]] = []
        for doc, doc_tokens, doc_tf in zip(self.corpus, self.doc_tokens, self.doc_tfs):
            if not q_vec or not doc_tokens:
                score = 0.0
            else:
                norm_d = math.sqrt(
                    sum(((1.0 + math.log(cnt)) * self.idf.get(tok, 1.0)) ** 2 for tok, cnt in doc_tf.items())
                )
                dot = sum(
                    q_vec[tok] * (1.0 + math.log(doc_tf[tok])) * self.idf.get(tok, 1.0)
                    for tok in q_set
                    if tok in doc_tf
                )
                score = dot / norm_d if norm_d > 0 else 0.0
            # 单语检索对与查询同语言的文档（含噪声）赋予轻微词面偏置
            if doc.language and query and any("\u0900" <= ch <= "\u0e7f" for ch in query):
                if any("\u0900" <= ch <= "\u0e7f" for ch in doc.text):
                    score += 0.03
            scored.append((doc, float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
