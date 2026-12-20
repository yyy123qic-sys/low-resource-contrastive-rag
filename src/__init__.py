"""面向低资源语言的大模型幻觉抑制 —— 对比式检索增强生成核心包。"""

from src.dataset import DatasetBundle, Document, LowResourceQADatasetLoader, QASample
from src.encoder import BilingualContrastiveEncoder, MultilingualCharNgramBackbone, ProjectionHead
from src.generator import (
    BaseLLMGenerator,
    LightweightLocalGenerator,
    LocalHFGenerator,
    OpenAICompatibleGenerator,
    create_generator,
)
from src.metrics import (
    aggregate_experiment_metrics,
    compute_accuracy,
    compute_exact_match,
    compute_hallucination_flag,
    compute_retrieval_metrics,
    compute_token_f1,
    normalize_text,
    tokenize_multilingual,
)
from src.reranker import (
    ContrastiveReranker,
    ContrastiveSample,
    InfoNCELoss,
    MonolingualBaselineRetriever,
    build_contrastive_pairs,
)
from src.verifier import (
    FactualConsistencyContrastiveLoss,
    FactualConsistencyVerifier,
    VerificationResult,
)

__version__ = "1.0.0"

__all__ = [
    "Document",
    "QASample",
    "DatasetBundle",
    "LowResourceQADatasetLoader",
    "ProjectionHead",
    "MultilingualCharNgramBackbone",
    "BilingualContrastiveEncoder",
    "ContrastiveSample",
    "InfoNCELoss",
    "ContrastiveReranker",
    "MonolingualBaselineRetriever",
    "build_contrastive_pairs",
    "FactualConsistencyContrastiveLoss",
    "VerificationResult",
    "FactualConsistencyVerifier",
    "BaseLLMGenerator",
    "OpenAICompatibleGenerator",
    "LocalHFGenerator",
    "LightweightLocalGenerator",
    "create_generator",
    "normalize_text",
    "tokenize_multilingual",
    "compute_exact_match",
    "compute_token_f1",
    "compute_accuracy",
    "compute_hallucination_flag",
    "compute_retrieval_metrics",
    "aggregate_experiment_metrics",
    "__version__",
]
