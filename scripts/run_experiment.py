"""一键运行 4 组对比实验并保存原始预测 JSONL 与汇总指标 CSV（支持 Colab Drive 断点续传）。

对比实验组：
1. `native_llm`               —— 原生 LLM（无检索增强）
2. `monolingual_rag`          —— 普通单语 RAG（TF-IDF 词面检索 + 无噪声过滤）
3. `contrastive_rag_no_verify`—— 对比式 RAG（无事实校验消融组）
4. `contrastive_rag_full`     —— 完整对比式 RAG + 事实一致性校验与修正

特性：
- 支持 `--output_dir` 指定 Google Drive 目录（防 Colab 断连丢数据）；
- 默认启用按方案/按噪声档位落盘与断点续传（`--resume`）；
- 支持 `--num_samples`（主实验，默认 100）与 `--noise_samples`（噪声扫描，默认 60）；
- 噪声扫描自动复用主实验中同 `noise_ratio` 的 4 组结果及 `native_llm` 的同样本推理，
  大幅缩短 T4 GPU 总耗时（约 25~40 分钟内完成全量实验）。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from tqdm import tqdm

# 确保从任意工作目录执行时都能正确导入 src 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DatasetBundle, LowResourceQADatasetLoader  # noqa: E402
from src.encoder import BilingualContrastiveEncoder  # noqa: E402
from src.generator import BaseLLMGenerator, create_generator  # noqa: E402
from src.metrics import (  # noqa: E402
    aggregate_experiment_metrics,
    compute_accuracy,
    compute_exact_match,
    compute_hallucination_flag,
    compute_token_f1,
)
from src.reranker import (  # noqa: E402
    ContrastiveReranker,
    MonolingualBaselineRetriever,
    build_contrastive_pairs,
)
from src.verifier import FactualConsistencyVerifier  # noqa: E402


METHOD_META: List[Tuple[str, str, bool]] = [
    ("native_llm", "原生 LLM", False),
    ("monolingual_rag", "普通单语 RAG", True),
    ("contrastive_rag_no_verify", "对比式 RAG(无校验)", True),
    ("contrastive_rag_full", "完整对比式 RAG+校验", True),
]

SUMMARY_FIELDS: List[str] = [
    "method_id",
    "method_label",
    "dataset",
    "noise_ratio",
    "num_samples",
    "hallucination_rate",
    "accuracy",
    "exact_match",
    "f1",
    "recall@1",
    "recall@3",
    "recall@5",
    "mrr",
    "avg_consistency",
    "avg_filtered_noise",
    "revision_rate",
    "correction_rate",
]

SWEEP_FIELDS: List[str] = [
    "noise_ratio",
    "method_id",
    "method_label",
    "hallucination_rate",
    "accuracy",
    "f1",
    "recall@3",
    "mrr",
    "revision_rate",
]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_jsonl(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        return None
    try:
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    except Exception:
        return None


def save_csv(rows: Sequence[Dict[str, Any]], path: Path, fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _build_summary_row(
    method_id: str,
    method_label: str,
    has_retrieval: bool,
    records: Sequence[Dict[str, Any]],
    bundle: DatasetBundle,
    recall_ks: Sequence[int],
) -> Dict[str, Any]:
    agg = aggregate_experiment_metrics(records, ks=recall_ks, has_retrieval=has_retrieval)
    return {
        "method_id": method_id,
        "method_label": method_label,
        "dataset": bundle.dataset_name,
        "noise_ratio": round(bundle.noise_ratio, 2),
        "num_samples": int(agg.get("num_samples", 0)),
        "hallucination_rate": round(agg.get("hallucination_rate", 0.0), 4),
        "accuracy": round(agg.get("accuracy", 0.0), 4),
        "exact_match": round(agg.get("exact_match", 0.0), 4),
        "f1": round(agg.get("f1", 0.0), 4),
        "recall@1": round(agg.get("recall@1", 0.0), 4),
        "recall@3": round(agg.get("recall@3", 0.0), 4),
        "recall@5": round(agg.get("recall@5", 0.0), 4),
        "mrr": round(agg.get("mrr", 0.0), 4),
        "avg_consistency": round(agg.get("avg_consistency", 0.0), 4),
        "avg_filtered_noise": round(agg.get("avg_filtered_noise", 0.0), 2),
        "revision_rate": round(agg.get("revision_rate", 0.0), 4),
        "correction_rate": round(agg.get("correction_rate", 0.0), 4),
    }


def _meta_matches(saved_meta: Optional[Dict[str, Any]], expected_meta: Dict[str, Any]) -> bool:
    if not saved_meta or "meta" not in saved_meta:
        return False
    return saved_meta.get("meta") == expected_meta


def _init_encoder_reranker_verifier(
    config: Dict[str, Any],
    encoder_backend: str,
) -> Tuple[BilingualContrastiveEncoder, ContrastiveReranker, FactualConsistencyVerifier]:
    enc_cfg = config.get("encoder", {})
    rer_cfg = config.get("reranker", {})
    ver_cfg = config.get("verifier", {})

    encoder = BilingualContrastiveEncoder(
        model_name=str(enc_cfg.get("model_name", "intfloat/multilingual-e5-small")),
        backend=encoder_backend,
        input_dim=int(enc_cfg.get("input_dim", 384)),
        projection_dim=int(enc_cfg.get("projection_dim", 256)),
        dropout=float(enc_cfg.get("dropout", 0.1)),
        max_length=int(enc_cfg.get("max_length", 256)),
        batch_size=int(enc_cfg.get("batch_size", 32)),
        freeze_backbone=bool(enc_cfg.get("freeze_backbone", True)),
        normalize_embeddings=bool(enc_cfg.get("normalize_embeddings", True)),
        device=str(config.get("project", {}).get("device", "auto")),
    )
    reranker = ContrastiveReranker(
        encoder=encoder,
        temperature=float(rer_cfg.get("temperature", 0.07)),
        score_threshold=float(rer_cfg.get("score_threshold", 0.35)),
        min_keep=int(rer_cfg.get("min_keep", 1)),
    )
    verifier = FactualConsistencyVerifier(
        encoder=encoder,
        consistency_threshold=float(ver_cfg.get("consistency_threshold", 0.62)),
        semantic_weight=float(ver_cfg.get("semantic_weight", 0.45)),
        lexical_weight=float(ver_cfg.get("lexical_weight", 0.55)),
        margin=float(ver_cfg.get("margin", 0.25)),
        temperature=float(ver_cfg.get("temperature", 0.1)),
        max_correction_rounds=int(ver_cfg.get("max_correction_rounds", 2)),
    )
    return encoder, reranker, verifier


def _evidence_preview(contexts: Sequence[str], max_chars: int = 240) -> str:
    joined = " | ".join(c.replace("\n", " ").strip()[:120] for c in contexts[:2])
    return joined[:max_chars]


def _make_record(
    sample: Any,
    retrieved_ids: List[str],
    retrieved_scores: List[float],
    retrieved_ctxs: Sequence[str],
    filtered_noise_cnt: int,
    raw_answer: str,
    final_answer: str,
    is_hallucination: bool,
    consistency_score: float,
    initial_consistency_score: float,
    semantic_score: float = 0.0,
    lexical_entailment_score: float = 0.0,
    unsupported_claims: Optional[List[str]] = None,
    revision_triggered: bool = False,
    hallucination_prompt: str = "",
    was_corrected: bool = False,
    correction_rounds: int = 0,
) -> Dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "language": sample.language,
        "question": sample.question,
        "gold_answers": sample.answers,
        "gold_doc_id": sample.gold_doc_id,
        "retrieved_doc_ids": retrieved_ids,
        "retrieved_scores": retrieved_scores,
        "retrieved_evidence_preview": _evidence_preview(retrieved_ctxs),
        "filtered_noise_count": filtered_noise_cnt,
        "raw_answer": raw_answer,
        "draft_prediction": raw_answer,
        "final_answer": final_answer,
        "prediction": final_answer,
        "accuracy": compute_accuracy(final_answer, sample.answers),
        "exact_match": compute_exact_match(final_answer, sample.answers),
        "f1": compute_token_f1(final_answer, sample.answers),
        "is_hallucination": is_hallucination,
        "consistency_score": round(consistency_score, 4),
        "initial_consistency_score": round(initial_consistency_score, 4),
        "semantic_score": round(semantic_score, 4),
        "lexical_entailment_score": round(lexical_entailment_score, 4),
        "unsupported_claims": unsupported_claims or [],
        "revision_triggered": revision_triggered,
        "hallucination_prompt": hallucination_prompt,
        "was_corrected": was_corrected,
        "correction_rounds": correction_rounds,
    }


def evaluate_four_methods(
    bundle: DatasetBundle,
    config: Dict[str, Any],
    encoder_backend: str,
    generator: BaseLLMGenerator,
    seed: int,
    raw_dir: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    ckpt_prefix: str = "main",
    resume: bool = False,
    generator_backend_name: str = "unknown",
    cached_native_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    save_raw_outputs: bool = True,
    show_progress: bool = False,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], List[float]]:
    """在同一数据集与含噪声知识库上完整评估 4 组对比方案，支持逐方案落盘与断点续传。"""
    ret_cfg = config.get("retrieval", {})
    rer_cfg = config.get("reranker", {})
    met_cfg = config.get("metrics", {})

    top_k = int(ret_cfg.get("top_k", 5))
    pool_size = int(ret_cfg.get("candidate_pool_size", 12))
    recall_ks = [int(k) for k in met_cfg.get("recall_ks", [1, 3, 5])]
    f1_thr = float(met_cfg.get("hallucination_f1_threshold", 0.35))
    sup_thr = float(met_cfg.get("hallucination_support_threshold", 0.40))

    meta: Dict[str, Any] = {
        "dataset": bundle.dataset_name,
        "num_samples": len(bundle.samples),
        "noise_ratio": round(bundle.noise_ratio, 4),
        "seed": seed,
        "encoder_backend": encoder_backend,
        "generator_backend": generator_backend_name,
    }
    ckpt_dir = (tables_dir / "checkpoints") if tables_dir is not None else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if save_raw_outputs and raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)

    # 先尝试加载已完成方案的断点
    raw_outputs: Dict[str, List[Dict[str, Any]]] = {}
    if resume and ckpt_dir is not None:
        for method_id, _, _ in METHOD_META:
            ckpt_path = ckpt_dir / f"{ckpt_prefix}_{method_id}.json"
            ckpt_data = load_json(ckpt_path)
            if not _meta_matches(ckpt_data, meta):
                continue
            loaded_records: Optional[List[Dict[str, Any]]] = None
            if save_raw_outputs and raw_dir is not None:
                loaded_records = load_jsonl(raw_dir / f"{method_id}.jsonl")
            elif ckpt_data and "records" in ckpt_data:
                loaded_records = ckpt_data["records"]
            if loaded_records is not None and len(loaded_records) == len(bundle.samples):
                raw_outputs[method_id] = loaded_records
                print(f"[Resume] 跳过已完成方案: {ckpt_prefix}/{method_id} ({len(loaded_records)} 条)")

    def _persist_method(method_id: str, records: List[Dict[str, Any]]) -> None:
        if save_raw_outputs and raw_dir is not None:
            save_jsonl(records, raw_dir / f"{method_id}.jsonl")
        if ckpt_dir is not None:
            payload: Dict[str, Any] = {"meta": meta, "method_id": method_id, "num_samples": len(records)}
            if not save_raw_outputs:
                payload["records"] = records
            save_json(payload, ckpt_dir / f"{ckpt_prefix}_{method_id}.json")
        # 每完成一个方案即刷新 summary_metrics.csv（仅主实验）
        if tables_dir is not None and ckpt_prefix == "main":
            partial_rows: List[Dict[str, Any]] = []
            for mid, mlabel, has_ret in METHOD_META:
                if mid in raw_outputs:
                    partial_rows.append(_build_summary_row(mid, mlabel, has_ret, raw_outputs[mid], bundle, recall_ks))
            save_csv(partial_rows, tables_dir / "summary_metrics.csv", SUMMARY_FIELDS)

    epoch_losses: List[float] = []
    need_encoder = any(mid not in raw_outputs for mid in ("monolingual_rag", "contrastive_rag_no_verify", "contrastive_rag_full"))

    encoder: Optional[BilingualContrastiveEncoder] = None
    reranker: Optional[ContrastiveReranker] = None
    verifier: Optional[FactualConsistencyVerifier] = None
    if need_encoder:
        encoder, reranker, verifier = _init_encoder_reranker_verifier(config, encoder_backend)
        trainable, total = encoder.trainable_parameter_summary()
        print(
            f"[Encoder] backend={encoder_backend} | freeze_backbone={encoder.freeze_backbone} | "
            f"trainable={trainable:,} / total={total:,} params"
        )

    # 仅在需要对比式方案时训练/加载投影头
    if reranker is not None and encoder is not None and (
        "contrastive_rag_no_verify" not in raw_outputs or "contrastive_rag_full" not in raw_outputs
    ):
        proj_path = (ckpt_dir / f"projection_{ckpt_prefix}.pt") if ckpt_dir is not None else None
        loss_meta_path = (ckpt_dir / f"projection_{ckpt_prefix}.json") if ckpt_dir is not None else None
        loaded_proj = False
        if resume and proj_path is not None and loss_meta_path is not None and proj_path.exists():
            loss_meta = load_json(loss_meta_path)
            if _meta_matches(loss_meta, meta):
                encoder.load_projection(proj_path)
                epoch_losses = [float(x) for x in loss_meta.get("epoch_losses", [])]  # type: ignore[union-attr]
                loaded_proj = True
                print(f"[Resume] 已加载缓存对比投影头权重: {proj_path.name}")

        if not loaded_proj:
            contrastive_pairs = build_contrastive_pairs(
                samples=bundle.samples,
                doc_map=bundle.doc_map,
                corpus=bundle.corpus,
                num_negatives=int(rer_cfg.get("num_negatives", 4)),
                seed=seed,
            )
            epoch_losses = reranker.train_contrastive(
                contrastive_samples=contrastive_pairs,
                epochs=int(rer_cfg.get("train_epochs", 6)),
                lr=float(rer_cfg.get("learning_rate", 3e-3)),
                batch_size=int(rer_cfg.get("batch_size", 8)),
                weight_decay=float(rer_cfg.get("weight_decay", 1e-4)),
                seed=seed,
            )
            if proj_path is not None and loss_meta_path is not None:
                encoder.save_projection(proj_path)
                save_json({"meta": meta, "epoch_losses": epoch_losses}, loss_meta_path)

    # -------- 1. 原生 LLM（无检索）--------
    if "native_llm" not in raw_outputs:
        native_records: List[Dict[str, Any]] = []
        reused_cnt = 0
        iterator = tqdm(bundle.samples, desc=f"[{ckpt_prefix}] 原生 LLM", disable=not show_progress)
        for sample in iterator:
            cached_rec = cached_native_by_id.get(sample.sample_id) if cached_native_by_id else None
            if cached_rec is not None:
                native_records.append(dict(cached_rec))
                reused_cnt += 1
                continue
            native_pred = generator.generate(
                question=sample.question,
                language=sample.language,
                contexts=None,
            )
            native_hall = compute_hallucination_flag(
                native_pred,
                sample.answers,
                gold_context=sample.gold_context,
                retrieved_contexts=None,
                f1_threshold=f1_thr,
                support_threshold=sup_thr,
            )
            native_records.append(
                _make_record(
                    sample=sample,
                    retrieved_ids=[],
                    retrieved_scores=[],
                    retrieved_ctxs=[],
                    filtered_noise_cnt=0,
                    raw_answer=native_pred,
                    final_answer=native_pred,
                    is_hallucination=native_hall,
                    consistency_score=0.0,
                    initial_consistency_score=0.0,
                )
            )
        if reused_cnt > 0:
            print(f"[Reuse] {ckpt_prefix}/native_llm 复用了 {reused_cnt}/{len(bundle.samples)} 条主实验推理结果")
        raw_outputs["native_llm"] = native_records
        _persist_method("native_llm", native_records)

    # -------- 2. 普通单语 RAG（TF-IDF 检索，无重排与噪声过滤）--------
    if "monolingual_rag" not in raw_outputs:
        assert verifier is not None
        mono_retriever = MonolingualBaselineRetriever(bundle.corpus)
        mono_records: List[Dict[str, Any]] = []
        iterator = tqdm(bundle.samples, desc=f"[{ckpt_prefix}] 普通单语 RAG", disable=not show_progress)
        for sample in iterator:
            mono_hits = mono_retriever.retrieve(sample.question, top_k=top_k)
            mono_ids = [d.doc_id for d, _ in mono_hits]
            mono_scores = [round(s, 4) for _, s in mono_hits]
            mono_ctxs = [d.text for d, _ in mono_hits]
            mono_pred = generator.generate(
                question=sample.question,
                language=sample.language,
                contexts=mono_ctxs,
            )
            mono_cscore, mono_sem, mono_lex, mono_unsup = verifier.score_answer(mono_pred, mono_ctxs)
            mono_hall = compute_hallucination_flag(
                mono_pred,
                sample.answers,
                gold_context=sample.gold_context,
                retrieved_contexts=mono_ctxs,
                f1_threshold=f1_thr,
                support_threshold=sup_thr,
            )
            mono_records.append(
                _make_record(
                    sample=sample,
                    retrieved_ids=mono_ids,
                    retrieved_scores=mono_scores,
                    retrieved_ctxs=mono_ctxs,
                    filtered_noise_cnt=0,
                    raw_answer=mono_pred,
                    final_answer=mono_pred,
                    is_hallucination=mono_hall,
                    consistency_score=mono_cscore,
                    initial_consistency_score=mono_cscore,
                    semantic_score=mono_sem,
                    lexical_entailment_score=mono_lex,
                    unsupported_claims=mono_unsup,
                )
            )
        raw_outputs["monolingual_rag"] = mono_records
        _persist_method("monolingual_rag", mono_records)

    # -------- 3. 对比式 RAG（无校验消融组）--------
    if "contrastive_rag_no_verify" not in raw_outputs:
        assert reranker is not None and verifier is not None
        no_verify_records: List[Dict[str, Any]] = []
        iterator = tqdm(bundle.samples, desc=f"[{ckpt_prefix}] 对比式 RAG(无校验)", disable=not show_progress)
        for sample in iterator:
            candidates = reranker.retrieve_candidates(sample.question, bundle.corpus, top_k=pool_size)
            kept, filtered = reranker.rerank_and_filter(
                query=sample.question,
                candidates=[d for d, _ in candidates],
                top_k=top_k,
            )
            kept_ids = [d.doc_id for d, _ in kept]
            kept_scores = [round(s, 4) for _, s in kept]
            kept_ctxs = [d.text for d, _ in kept]
            filtered_noise_cnt = sum(1 for d, _ in filtered if d.is_noise)

            crag_draft = generator.generate(
                question=sample.question,
                language=sample.language,
                contexts=kept_ctxs,
            )
            draft_cscore, draft_sem, draft_lex, draft_unsup = verifier.score_answer(crag_draft, kept_ctxs)
            draft_hall = compute_hallucination_flag(
                crag_draft,
                sample.answers,
                gold_context=sample.gold_context,
                retrieved_contexts=kept_ctxs,
                f1_threshold=f1_thr,
                support_threshold=sup_thr,
            )
            no_verify_records.append(
                _make_record(
                    sample=sample,
                    retrieved_ids=kept_ids,
                    retrieved_scores=kept_scores,
                    retrieved_ctxs=kept_ctxs,
                    filtered_noise_cnt=filtered_noise_cnt,
                    raw_answer=crag_draft,
                    final_answer=crag_draft,
                    is_hallucination=draft_hall,
                    consistency_score=draft_cscore,
                    initial_consistency_score=draft_cscore,
                    semantic_score=draft_sem,
                    lexical_entailment_score=draft_lex,
                    unsupported_claims=draft_unsup,
                )
            )
        raw_outputs["contrastive_rag_no_verify"] = no_verify_records
        _persist_method("contrastive_rag_no_verify", no_verify_records)

    # -------- 4. 完整对比式 RAG + 事实一致性校验修正（直接复用第 3 组草稿与证据，避免重复推理）--------
    if "contrastive_rag_full" not in raw_outputs:
        assert verifier is not None
        draft_records = raw_outputs["contrastive_rag_no_verify"]
        full_records: List[Dict[str, Any]] = []
        iterator = tqdm(
            zip(bundle.samples, draft_records),
            total=len(bundle.samples),
            desc=f"[{ckpt_prefix}] 完整对比式 RAG+校验",
            disable=not show_progress,
        )
        for sample, draft_rec in iterator:
            kept_ids = list(draft_rec.get("retrieved_doc_ids", []))
            kept_scores = list(draft_rec.get("retrieved_scores", []))
            kept_ctxs = [bundle.doc_map[did].text for did in kept_ids if did in bundle.doc_map]
            filtered_noise_cnt = int(draft_rec.get("filtered_noise_count", 0))
            crag_draft = str(draft_rec.get("raw_answer", draft_rec.get("prediction", "")))

            ver_res = verifier.verify_and_correct(
                question=sample.question,
                draft_answer=crag_draft,
                contexts=kept_ctxs,
                generator=generator,
            )
            full_pred = ver_res.corrected_answer
            full_hall = compute_hallucination_flag(
                full_pred,
                sample.answers,
                gold_context=sample.gold_context,
                retrieved_contexts=kept_ctxs,
                f1_threshold=f1_thr,
                support_threshold=sup_thr,
            )
            full_records.append(
                _make_record(
                    sample=sample,
                    retrieved_ids=kept_ids,
                    retrieved_scores=kept_scores,
                    retrieved_ctxs=kept_ctxs,
                    filtered_noise_cnt=filtered_noise_cnt,
                    raw_answer=crag_draft,
                    final_answer=full_pred,
                    is_hallucination=full_hall,
                    consistency_score=ver_res.consistency_score,
                    initial_consistency_score=ver_res.initial_consistency_score,
                    semantic_score=ver_res.semantic_score,
                    lexical_entailment_score=ver_res.lexical_entailment_score,
                    unsupported_claims=ver_res.unsupported_claims,
                    revision_triggered=ver_res.revision_triggered,
                    hallucination_prompt=ver_res.hallucination_prompt,
                    was_corrected=ver_res.was_corrected,
                    correction_rounds=ver_res.correction_rounds,
                )
            )
        raw_outputs["contrastive_rag_full"] = full_records
        _persist_method("contrastive_rag_full", full_records)

    summary_rows = [
        _build_summary_row(method_id, method_label, has_retrieval, raw_outputs[method_id], bundle, recall_ks)
        for method_id, method_label, has_retrieval in METHOD_META
    ]
    return raw_outputs, summary_rows, epoch_losses


def print_summary_table(rows: Sequence[Dict[str, Any]]) -> None:
    print("\n" + "=" * 112)
    print(
        f"{'方案名称':<22} | {'幻觉率↓':>8} | {'准确率↑':>8} | {'F1↑':>7} | "
        f"{'R@1':>6} | {'R@3':>6} | {'R@5':>6} | {'MRR':>6} | {'一致度':>6} | {'修正触发率':>8}"
    )
    print("-" * 112)
    for r in rows:
        print(
            f"{str(r['method_label']):<20} | "
            f"{float(r['hallucination_rate']) * 100:>7.1f}% | "
            f"{float(r['accuracy']) * 100:>7.1f}% | "
            f"{float(r['f1']):>7.3f} | "
            f"{float(r['recall@1']):>6.3f} | "
            f"{float(r['recall@3']):>6.3f} | "
            f"{float(r['recall@5']):>6.3f} | "
            f"{float(r['mrr']):>6.3f} | "
            f"{float(r['avg_consistency']):>6.3f} | "
            f"{float(r.get('revision_rate', 0.0)) * 100:>7.1f}%"
        )
    print("=" * 112)


def _sweep_rows_from_summary(ratio: float, summary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "noise_ratio": round(ratio, 2),
            "method_id": row["method_id"],
            "method_label": row["method_label"],
            "hallucination_rate": row["hallucination_rate"],
            "accuracy": row["accuracy"],
            "f1": row["f1"],
            "recall@3": row["recall@3"],
            "mrr": row["mrr"],
            "revision_rate": row.get("revision_rate", 0.0),
        }
        for row in summary_rows
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="低资源语言对比式 RAG 幻觉抑制 4 组对比实验运行器")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "config.yaml", help="配置文件路径")
    parser.add_argument("--output_dir", type=Path, default=None, help="覆盖输出目录（如 Colab Google Drive 路径）")
    parser.add_argument("--smoke_test", action="store_true", help="快速冒烟测试（离线演示集 + 轻量编码器/生成器）")
    parser.add_argument("--demo_mode", action="store_true", help="仅使用内置演示数据集（不下载 HuggingFace 数据）")
    parser.add_argument("--dataset", choices=["tydiqa", "xquad"], default=None, help="覆盖数据集名称")
    parser.add_argument("--encoder_backend", choices=["hf", "lightweight"], default=None, help="覆盖编码器后端")
    parser.add_argument(
        "--generator_backend",
        choices=["openai_compatible", "local_hf", "lightweight"],
        default=None,
        help="覆盖 LLM 生成器后端",
    )
    parser.add_argument("--num_samples", type=int, default=None, help="主实验样本数（默认取配置 100）")
    parser.add_argument("--max_samples", type=int, default=None, help="--num_samples 的兼容别名")
    parser.add_argument("--noise_samples", type=int, default=None, help="噪声鲁棒性扫描样本数（默认取配置 60）")
    parser.add_argument("--noise_ratio", type=float, default=None, help="覆盖主实验噪声比例")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="启用/禁用断点续传（正式运行默认启用，--smoke_test 默认禁用）",
    )
    parser.add_argument("--skip_noise_sweep", action="store_true", help="跳过多噪声比例鲁棒性扫描")
    parser.add_argument("--plot", action="store_true", help="实验结束后立即调用 plot_results.py 生成图表")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    seed = int(config.get("project", {}).get("seed", 42))
    set_global_seed(seed)

    results_dir = args.output_dir if args.output_dir is not None else (
        PROJECT_ROOT / str(config.get("project", {}).get("results_dir", "results"))
    )
    raw_dir = results_dir / "raw"
    tables_dir = results_dir / "tables"
    ckpt_dir = tables_dir / "checkpoints"

    ds_cfg = config.get("dataset", {})
    enc_cfg = config.get("encoder", {})

    demo_mode = bool(args.smoke_test or args.demo_mode or ds_cfg.get("demo_mode", False))
    dataset_name = args.dataset or str(ds_cfg.get("name", "tydiqa"))
    hf_config = str(ds_cfg.get("hf_config", "secondary_task"))
    languages = list(ds_cfg.get("languages", ["swahili", "telugu", "bengali"]))

    requested_samples = args.num_samples if args.num_samples is not None else args.max_samples
    if args.smoke_test:
        num_samples = int(requested_samples if requested_samples is not None else 18)
        noise_samples = int(args.noise_samples if args.noise_samples is not None else 18)
        encoder_backend = args.encoder_backend or "lightweight"
        generator_backend: Optional[str] = args.generator_backend or "lightweight"
        resume = bool(args.resume) if args.resume is not None else False
        config.setdefault("reranker", {})["train_epochs"] = 5
    else:
        num_samples = int(requested_samples if requested_samples is not None else ds_cfg.get("max_samples", 100))
        noise_samples = int(args.noise_samples if args.noise_samples is not None else ds_cfg.get("noise_samples", 60))
        encoder_backend = args.encoder_backend or str(enc_cfg.get("backend", "hf"))
        generator_backend = args.generator_backend
        resume = True if args.resume is None else bool(args.resume)

    noise_ratio = float(args.noise_ratio if args.noise_ratio is not None else ds_cfg.get("noise_ratio", 0.4))
    sweep_ratios = [float(x) for x in ds_cfg.get("noise_sweep_ratios", [0.0, 0.2, 0.4, 0.6])]
    resolved_gen_backend = (generator_backend or str(config.get("generator", {}).get("backend", "openai_compatible"))).lower()

    print(
        f"[Experiment] dataset={dataset_name} (demo={demo_mode}) | "
        f"num_samples={num_samples} | noise_samples={noise_samples} | noise_ratio={noise_ratio:.2f} | "
        f"encoder={encoder_backend} | generator={resolved_gen_backend} | resume={resume}"
    )
    print(f"[Output] results_dir={results_dir}")

    loader = LowResourceQADatasetLoader(
        dataset_name=dataset_name,
        hf_config=hf_config,
        languages=languages,
        max_samples=num_samples,
        noise_ratio=noise_ratio,
        seed=seed,
        demo_mode=demo_mode,
    )
    bundle = loader.load()
    num_noise = sum(1 for d in bundle.corpus if d.is_noise)
    print(
        f"[Data] 已加载主实验样本 {len(bundle.samples)} 条，知识库共 {len(bundle.corpus)} 篇文档"
        f"（干净={len(bundle.corpus) - num_noise}，噪声={num_noise}）"
    )

    generator = create_generator(config, backend_override=generator_backend)

    # 运行主对比实验（每完成一个方案立即落盘）
    raw_outputs, summary_rows, epoch_losses = evaluate_four_methods(
        bundle=bundle,
        config=config,
        encoder_backend=encoder_backend,
        generator=generator,
        seed=seed,
        raw_dir=raw_dir,
        tables_dir=tables_dir,
        ckpt_prefix="main",
        resume=resume,
        generator_backend_name=resolved_gen_backend,
        save_raw_outputs=True,
        show_progress=not args.smoke_test,
    )

    save_csv(summary_rows, tables_dir / "summary_metrics.csv", SUMMARY_FIELDS)
    if epoch_losses:
        loss_rows = [{"epoch": idx + 1, "infonce_loss": round(loss, 5)} for idx, loss in enumerate(epoch_losses)]
        save_csv(loss_rows, tables_dir / "training_loss.csv", ["epoch", "infonce_loss"])

    print_summary_table(summary_rows)
    if epoch_losses:
        print(f"[InfoNCE] 对比投影头训练完成：loss {epoch_losses[0]:.4f} -> {epoch_losses[-1]:.4f}")

    # 噪声比例鲁棒性扫描（自动复用同 noise_ratio 主实验结果与 native_llm 同样本预测）
    if not args.skip_noise_sweep:
        sweep_rows: List[Dict[str, Any]] = []
        main_native_by_id = {rec["sample_id"]: rec for rec in raw_outputs.get("native_llm", [])}
        print(f"\n[Noise Sweep] 正在扫描噪声比例: {sweep_ratios}（noise_samples={noise_samples}）")

        for ratio in sweep_ratios:
            tag = f"noise_r{int(round(ratio * 100)):02d}"
            ratio_ckpt_path = ckpt_dir / f"{tag}.json"
            ratio_meta = {
                "dataset": bundle.dataset_name,
                "noise_ratio": round(ratio, 4),
                "noise_samples": noise_samples,
                "seed": seed,
                "encoder_backend": encoder_backend,
                "generator_backend": resolved_gen_backend,
            }

            if resume and ratio_ckpt_path.exists():
                saved = load_json(ratio_ckpt_path)
                if _meta_matches(saved, ratio_meta) and saved and "rows" in saved:
                    print(f"[Resume] 跳过已完成噪声档位: {ratio:.2f}")
                    sweep_rows.extend(saved["rows"])
                    save_csv(sweep_rows, tables_dir / "noise_robustness.csv", SWEEP_FIELDS)
                    continue

            # 若噪声比例与主实验相同，直接复用主实验 4 组结果，节省约 25% T4 推理耗时
            if abs(ratio - noise_ratio) < 1e-6:
                r_rows = _sweep_rows_from_summary(ratio, summary_rows)
                print(f"[Reuse] 噪声比例 {ratio:.2f} 直接复用主实验 4 组结果（避免重复推理）")
                save_json({"meta": ratio_meta, "rows": r_rows, "reused_main": True}, ratio_ckpt_path)
                sweep_rows.extend(r_rows)
                save_csv(sweep_rows, tables_dir / "noise_robustness.csv", SWEEP_FIELDS)
                continue

            sweep_loader = LowResourceQADatasetLoader(
                dataset_name=dataset_name,
                hf_config=hf_config,
                languages=languages,
                max_samples=noise_samples,
                noise_ratio=ratio,
                seed=seed,
                demo_mode=demo_mode,
            )
            sweep_bundle = sweep_loader.load()
            _, r_summary, _ = evaluate_four_methods(
                bundle=sweep_bundle,
                config=config,
                encoder_backend=encoder_backend,
                generator=generator,
                seed=seed,
                raw_dir=None,
                tables_dir=tables_dir,
                ckpt_prefix=tag,
                resume=resume,
                generator_backend_name=resolved_gen_backend,
                cached_native_by_id=main_native_by_id,
                save_raw_outputs=False,
                show_progress=not args.smoke_test,
            )
            r_rows = _sweep_rows_from_summary(ratio, r_summary)
            save_json({"meta": ratio_meta, "rows": r_rows, "reused_main": False}, ratio_ckpt_path)
            sweep_rows.extend(r_rows)
            save_csv(sweep_rows, tables_dir / "noise_robustness.csv", SWEEP_FIELDS)
            print(f"[Checkpoint] 已落盘噪声档位 {ratio:.2f} -> {tables_dir / 'noise_robustness.csv'}")

    print(f"\n[Done] 原始预测已写入 {raw_dir}，汇总表格已写入 {tables_dir}")

    if args.plot:
        from scripts.plot_results import generate_all_plots

        generate_all_plots(tables_dir=tables_dir, figures_dir=results_dir / "figures")


if __name__ == "__main__":
    main()
