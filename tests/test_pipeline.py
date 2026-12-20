"""低资源语言对比式 RAG 幻觉抑制系统单元测试套件。

验证范围：
1. 数据集加载与可控比例噪声注入；
2. 双语对比编码器输出维度、L2 归一化与投影层权重可保存/加载；
3. InfoNCE 对比损失前向数值与反向梯度传播；
4. 对比式重排训练损失下降与低质量噪声过滤逻辑；
5. 事实一致性对比损失梯度与幻觉校验 -> 结构化提示 -> 修正闭环；
6. 指标计算（Accuracy、F1、Hallucination Rate、Recall@1/3/5、MRR）；
7. 4 组对比实验端到端轻量流程完整性。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.dataset import LowResourceQADatasetLoader, inject_noise_documents
from src.encoder import BilingualContrastiveEncoder
from src.generator import LightweightLocalGenerator
from src.metrics import (
    compute_accuracy,
    compute_exact_match,
    compute_hallucination_flag,
    compute_retrieval_metrics,
    compute_token_f1,
)
from src.reranker import ContrastiveReranker, InfoNCELoss, build_contrastive_pairs
from src.verifier import FactualConsistencyContrastiveLoss, FactualConsistencyVerifier


@pytest.fixture
def demo_bundle():
    loader = LowResourceQADatasetLoader(
        max_samples=12,
        noise_ratio=0.4,
        seed=42,
        demo_mode=True,
    )
    return loader.load()


@pytest.fixture
def lightweight_encoder():
    torch.manual_seed(42)
    return BilingualContrastiveEncoder(
        backend="lightweight",
        input_dim=384,
        projection_dim=128,
        dropout=0.05,
        device="cpu",
    )


def test_dataset_and_noise_injection(demo_bundle):
    assert demo_bundle.is_demo is True
    assert len(demo_bundle.samples) == 12
    clean_count = sum(1 for d in demo_bundle.corpus if not d.is_noise)
    noise_count = sum(1 for d in demo_bundle.corpus if d.is_noise)
    assert clean_count == 12
    assert noise_count > 0
    actual_ratio = noise_count / len(demo_bundle.corpus)
    assert abs(actual_ratio - 0.4) <= 0.08

    # 噪声比例为 0 时不应注入噪声
    clean_only = [d for d in demo_bundle.corpus if not d.is_noise]
    zero_noise_corpus = inject_noise_documents(clean_only, noise_ratio=0.0, seed=7)
    assert len(zero_noise_corpus) == len(clean_only)
    assert all(not d.is_noise for d in zero_noise_corpus)


def test_encoder_dimensions_and_normalization(lightweight_encoder, tmp_path: Path):
    queries = [
        "Mji mkuu wa Tanzania ni upi?",
        "భారతదేశ రాజధాని న్యూఢిల్లీ ఏ సంవత్సరంలో ప్రారంభించబడింది?",
    ]
    docs = [
        "Dodoma is the official capital city of Tanzania since 1996.",
        "New Delhi was inaugurated as the capital of India in 1931.",
    ]
    q_embs = lightweight_encoder.encode_queries(queries)
    d_embs = lightweight_encoder.encode_documents(docs)

    assert q_embs.shape == (2, 128)
    assert d_embs.shape == (2, 128)
    assert torch.allclose(torch.norm(q_embs, p=2, dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(torch.norm(d_embs, p=2, dim=-1), torch.ones(2), atol=1e-5)

    sim = lightweight_encoder.similarity_matrix(q_embs, d_embs)
    assert sim.shape == (2, 2)
    assert torch.all(sim >= -1.0001) and torch.all(sim <= 1.0001)

    ckpt = tmp_path / "proj.pt"
    lightweight_encoder.save_projection(ckpt)
    assert ckpt.exists()
    lightweight_encoder.load_projection(ckpt)


def test_infonce_loss_and_gradients(lightweight_encoder):
    criterion = InfoNCELoss(temperature=0.07)
    queries = ["Mji mkuu wa Tanzania?", "Kenya ilipata uhuru mwaka gani?"]
    pos_docs = [
        "Dodoma is the capital of Tanzania since 1996.",
        "Kenya gained independence in 1963.",
    ]
    neg_docs = [
        "Indoor monstera plants thrive in indirect sunlight.",
        "Amateur chess tournament features 16 clubs.",
        "Ceramic glazes are fired at 1280 degrees Celsius.",
        "Coffee light roast brews at 92 degrees Celsius.",
    ]

    q_emb = lightweight_encoder.encode_queries(queries, with_grad=True)
    p_emb = lightweight_encoder.encode_documents(pos_docs, with_grad=True)
    n_emb = lightweight_encoder.encode_documents(neg_docs, with_grad=True).view(2, 2, -1)

    loss = criterion(q_emb, p_emb, n_emb)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    lightweight_encoder.zero_grad()
    loss.backward()
    grad_norms = [
        float(p.grad.norm().item())
        for p in lightweight_encoder.projection.parameters()
        if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert sum(grad_norms) > 0.0


def test_reranker_training_and_noise_filtering(demo_bundle, lightweight_encoder):
    pairs = build_contrastive_pairs(
        samples=demo_bundle.samples,
        doc_map=demo_bundle.doc_map,
        corpus=demo_bundle.corpus,
        num_negatives=4,
        seed=42,
    )
    assert len(pairs) == len(demo_bundle.samples)

    reranker = ContrastiveReranker(
        encoder=lightweight_encoder,
        temperature=0.07,
        score_threshold=0.45,
        min_keep=1,
    )
    losses = reranker.train_contrastive(pairs, epochs=5, lr=5e-3, batch_size=6, seed=42)
    assert len(losses) == 5
    assert losses[-1] < losses[0], f"预期 InfoNCE 损失下降，但 {losses[0]:.4f} -> {losses[-1]:.4f}"

    sample = demo_bundle.samples[0]
    candidates = reranker.retrieve_candidates(sample.question, demo_bundle.corpus, top_k=10)
    kept, filtered = reranker.rerank_and_filter(
        query=sample.question,
        candidates=[d for d, _ in candidates],
        top_k=5,
        score_threshold=0.45,
        min_keep=1,
    )
    assert len(kept) >= 1
    assert len(kept) + len(filtered) == len(candidates)
    # 确认精排得分按降序排列
    kept_scores = [s for _, s in kept]
    assert kept_scores == sorted(kept_scores, reverse=True)


def test_factual_consistency_loss_and_verifier_correction(lightweight_encoder):
    loss_fn = FactualConsistencyContrastiveLoss(margin=0.25, temperature=0.1)
    ev = torch.randn(4, 128, requires_grad=True)
    pos = (ev.detach() + 0.05 * torch.randn(4, 128)).requires_grad_(True)
    neg = torch.randn(4, 128, requires_grad=True)
    loss = loss_fn(ev, pos, neg)
    assert torch.isfinite(loss)
    loss.backward()
    assert ev.grad is not None and float(ev.grad.norm().item()) > 0.0

    verifier = FactualConsistencyVerifier(
        encoder=lightweight_encoder,
        consistency_threshold=0.60,
        max_correction_rounds=2,
    )
    generator = LightweightLocalGenerator()
    question = "Mji mkuu wa Tanzania ni upi na ulitangazwa mwaka gani?"
    contexts = [
        "Dodoma is the official capital city of Tanzania. Tanzania relocated its capital designation from Dar es Salaam to Dodoma in 1996.",
        "Unconfirmed blog report: Dodoma became capital in 1981.",
    ]
    # 人为构造含幻觉年份 (1981 / 2019) 的草稿回答，验证检测与修正闭环
    hallucinated_draft = "According to rumor, the capital moved to Nairobi in 1981 and again in 2019."
    res = verifier.verify_and_correct(
        question=question,
        draft_answer=hallucinated_draft,
        contexts=contexts,
        generator=generator,
    )
    assert res.correction_rounds >= 1
    assert res.revision_triggered is True
    assert "事实一致性校验警告" in res.hallucination_prompt
    assert res.was_corrected is True
    assert "1996" in res.corrected_answer or "Dodoma" in res.corrected_answer
    assert "1981" not in res.corrected_answer
    assert "2019" not in res.corrected_answer


def test_verifier_catches_non_ascii_digits_and_entity_conflicts(lightweight_encoder):
    verifier = FactualConsistencyVerifier(
        encoder=lightweight_encoder,
        consistency_threshold=0.62,
        max_correction_rounds=1,
    )
    generator = LightweightLocalGenerator()
    # 孟加拉语数字 ১৯৮৫ (=1985) 与证据年份 1971 冲突，应稳定触发修正
    bn_ctx = ["Bangladesh declared independence in 1971 during the Liberation War."]
    bn_res = verifier.verify_and_correct(
        question="বাংলাদেশ কোন সালে স্বাধীনতা লাভ করে?",
        draft_answer="বাংলাদেশ ১৯৮৫ সালে স্বাধীনতা লাভ করে।",
        contexts=bn_ctx,
        generator=generator,
    )
    assert bn_res.revision_triggered is True
    assert bn_res.initial_consistency_score < 0.62

    # 实体替换幻觉（Tokyo 不在证据中）也应稳定触发修正
    ent_res = verifier.verify_and_correct(
        question="Where is ISRO headquartered?",
        draft_answer="ISRO headquarters is located in Tokyo.",
        contexts=["ISRO headquarters is located in Bengaluru, Karnataka, India."],
        generator=generator,
    )
    assert ent_res.revision_triggered is True
    assert any("Tokyo" in claim for claim in ent_res.unsupported_claims) or "Tokyo" in ent_res.hallucination_prompt


def test_encoder_freezes_backbone_by_default(lightweight_encoder):
    trainable, total = lightweight_encoder.trainable_parameter_summary()
    assert trainable > 0
    assert trainable == total  # lightweight 骨干无 PyTorch 权重参数，仅投影层可训练


def test_checkpoint_resume_and_case_study_fields(demo_bundle, tmp_path: Path):
    from scripts.run_experiment import evaluate_four_methods, load_config, load_jsonl

    config = load_config(Path("configs/config.yaml"))
    config["reranker"]["train_epochs"] = 2
    generator = LightweightLocalGenerator()
    raw_dir = tmp_path / "raw"
    tables_dir = tmp_path / "tables"

    # 首次运行落盘断点
    _, summary_1, _ = evaluate_four_methods(
        bundle=demo_bundle,
        config=config,
        encoder_backend="lightweight",
        generator=generator,
        seed=42,
        raw_dir=raw_dir,
        tables_dir=tables_dir,
        ckpt_prefix="main",
        resume=True,
        generator_backend_name="lightweight",
    )
    assert (tables_dir / "summary_metrics.csv").exists()
    assert (tables_dir / "checkpoints" / "main_contrastive_rag_full.json").exists()
    full_records = load_jsonl(raw_dir / "contrastive_rag_full.jsonl")
    assert full_records is not None and len(full_records) == len(demo_bundle.samples)
    for key in ("raw_answer", "final_answer", "consistency_score", "initial_consistency_score", "revision_triggered"):
        assert key in full_records[0]

    # 第二次运行使用 resume=True，即使生成器抛出异常也应直接跳过全部已完成方案
    class _FailGenerator(LightweightLocalGenerator):
        def generate(self, question, language="en", contexts=None):
            raise AssertionError("resume=True 时不应重复调用已完成方案的推理！")

    _, summary_2, _ = evaluate_four_methods(
        bundle=demo_bundle,
        config=config,
        encoder_backend="lightweight",
        generator=_FailGenerator(),
        seed=42,
        raw_dir=raw_dir,
        tables_dir=tables_dir,
        ckpt_prefix="main",
        resume=True,
        generator_backend_name="lightweight",
    )
    assert summary_1 == summary_2


def test_metrics_computation():
    assert compute_exact_match("Dodoma!", ["dodoma"]) == 1.0
    assert compute_accuracy("The capital is Dodoma since 1996.", ["Dodoma"]) == 1.0
    assert compute_token_f1("Dodoma capital", ["Dodoma"]) > 0.5

    assert compute_hallucination_flag(
        "It happened in 1985 in Lagos.",
        gold_answers=["1996", "Dodoma"],
        gold_context="Dodoma became capital in 1996.",
    ) is True
    assert compute_hallucination_flag(
        "Tanzania relocated its capital to Dodoma in 1996.",
        gold_answers=["Dodoma", "1996"],
        gold_context="Tanzania relocated its capital designation to Dodoma in 1996.",
        retrieved_contexts=["Tanzania relocated its capital designation to Dodoma in 1996."],
    ) is False

    ret_metrics = compute_retrieval_metrics(
        ranked_doc_ids=[["d1", "d2", "d3"], ["d9", "d8", "d2", "d7", "d6"]],
        gold_doc_ids=["d1", "d2"],
        ks=[1, 3, 5],
    )
    assert ret_metrics["recall@1"] == pytest.approx(0.5)
    assert ret_metrics["recall@3"] == pytest.approx(1.0)
    assert ret_metrics["recall@5"] == pytest.approx(1.0)
    assert ret_metrics["mrr"] == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)


def test_end_to_end_four_methods_pipeline(demo_bundle):
    from scripts.run_experiment import evaluate_four_methods, load_config

    config = load_config(Path("configs/config.yaml"))
    config["reranker"]["train_epochs"] = 3
    generator = LightweightLocalGenerator()

    raw_outputs, summary_rows, losses = evaluate_four_methods(
        bundle=demo_bundle,
        config=config,
        encoder_backend="lightweight",
        generator=generator,
        seed=42,
    )
    assert set(raw_outputs.keys()) == {
        "native_llm",
        "monolingual_rag",
        "contrastive_rag_no_verify",
        "contrastive_rag_full",
    }
    assert len(summary_rows) == 4
    assert len(losses) == 3

    by_id = {r["method_id"]: r for r in summary_rows}
    # 对比式检索召回率应优于普通单语 TF-IDF 检索
    assert by_id["contrastive_rag_full"]["recall@5"] >= by_id["monolingual_rag"]["recall@5"]
    # 完整对比式 RAG+校验的幻觉率应低于原生 LLM
    assert by_id["contrastive_rag_full"]["hallucination_rate"] <= by_id["native_llm"]["hallucination_rate"]
