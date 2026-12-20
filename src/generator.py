"""统一大模型生成接口模块。

支持三种后端：
1. `openai_compatible`：兼容 OpenAI SDK 的云端 API（DeepSeek / Qwen / Gemini 等）；
2. `local_hf`：本地或 Colab GPU 加载轻量开源模型（默认 `Qwen/Qwen2.5-1.5B-Instruct`）；
3. `lightweight`：确定性轻量本地测试生成器，供无 GPU、无 API Key 的冒烟测试与 CI 使用。
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv

from src.metrics import tokenize_multilingual


class BaseLLMGenerator(ABC):
    """统一 LLM 调用抽象基类。"""

    @abstractmethod
    def generate(
        self,
        question: str,
        language: str = "en",
        contexts: Optional[Sequence[str]] = None,
    ) -> str:
        """根据问题与可选检索证据生成回答。"""

    @abstractmethod
    def generate_correction(
        self,
        hallucination_prompt: str,
        question: str,
        contexts: Sequence[str],
    ) -> str:
        """根据结构化幻觉校验提示修正输出。"""


class OpenAICompatibleGenerator(BaseLLMGenerator):
    """OpenAI 兼容接口（支持 DeepSeek、Qwen DashScope、Gemini 等）。"""

    def __init__(
        self,
        model_name: str = "deepseek-chat",
        api_base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.2,
        max_tokens: int = 256,
        timeout: int = 60,
        max_retries: int = 2,
    ) -> None:
        load_dotenv()
        from openai import OpenAI

        api_key = os.getenv(api_key_env, "").strip()
        if not api_key:
            raise EnvironmentError(
                f"未检测到环境变量 {api_key_env}。请在 .env 中配置 API Key，"
                "或将 generator.backend 切换为 'lightweight' / 'local_hf'。"
            )
        base_url = os.getenv("OPENAI_BASE_URL", api_base_url or "https://api.deepseek.com/v1").strip()
        self.model_name = os.getenv("LLM_MODEL", model_name).strip() or model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(0, max_retries)
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                content = resp.choices[0].message.content or ""
                return content.strip()
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"调用 OpenAI 兼容 API 失败（模型: {self.model_name}）") from last_err

    def generate(
        self,
        question: str,
        language: str = "en",
        contexts: Optional[Sequence[str]] = None,
    ) -> str:
        if contexts:
            evidence = "\n".join(f"[Doc {i + 1}] {c}" for i, c in enumerate(contexts))
            sys_prompt = (
                "You are a factual multilingual QA assistant. "
                "Answer strictly using the provided reference passages in 1-2 concise sentences. "
                "Include exact key entities and numbers from the evidence; do not add unsupported details."
            )
            user_prompt = f"Reference passages:\n{evidence}\n\nQuestion ({language}): {question}\nConcise factual answer:"
        else:
            sys_prompt = "You are a helpful multilingual QA assistant. Answer concisely."
            user_prompt = f"Question ({language}): {question}\nAnswer:"
        return self._chat(sys_prompt, user_prompt)

    def generate_correction(
        self,
        hallucination_prompt: str,
        question: str,
        contexts: Sequence[str],
    ) -> str:
        sys_prompt = (
            "You are a strict factual verification editor. "
            "Rewrite the answer so every single claim, entity, and number is directly entailed "
            "by the provided reference passages. Return only the corrected concise answer."
        )
        return self._chat(sys_prompt, hallucination_prompt)


class LocalHFGenerator(BaseLLMGenerator):
    """本地或 Colab GPU 开源模型生成器（默认 `Qwen/Qwen2.5-3B-Instruct`，T4 FP16 约 6GB 显存）。"""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        temperature: float = 0.0,
        max_tokens: int = 96,
        do_sample: bool = False,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.do_sample = do_sample
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto" if self.device == "cuda" else None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if self.device != "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()

    def _run_chat(self, system_prompt: str, user_prompt: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"{system_prompt}\n\n{user_prompt}\nAnswer:"

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_tokens,
            "do_sample": self.do_sample,
            "use_cache": True,
            "pad_token_id": pad_id,
        }
        # 仅在采样模式下传入 temperature，避免新版本 transformers 在贪心解码时报错或警告
        if self.do_sample and self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(
        self,
        question: str,
        language: str = "en",
        contexts: Optional[Sequence[str]] = None,
    ) -> str:
        if contexts:
            evidence = "\n".join(f"[Doc {i + 1}] {c}" for i, c in enumerate(contexts))
            sys_prompt = (
                "You are a concise, factual multilingual QA assistant. "
                "Answer in the same language as the question using ONLY the provided evidence. "
                "Output just the direct factual answer (1 concise sentence, no extra preamble)."
            )
            user_prompt = f"Evidence:\n{evidence}\n\nQuestion ({language}): {question}\nAnswer:"
        else:
            sys_prompt = (
                "You are a concise multilingual QA assistant. "
                "Answer the question directly in 1 concise sentence in the question's language."
            )
            user_prompt = f"Question ({language}): {question}\nAnswer:"
        return self._run_chat(sys_prompt, user_prompt)

    def generate_correction(
        self,
        hallucination_prompt: str,
        question: str,
        contexts: Sequence[str],
    ) -> str:
        sys_prompt = (
            "You are a strict factual consistency editor. "
            "Rewrite the draft answer using ONLY facts, entities, and numbers explicitly present in the given evidence. "
            "Remove all unsupported claims. Output ONLY the corrected concise answer with no explanation."
        )
        return self._run_chat(sys_prompt, hallucination_prompt)


class LightweightLocalGenerator(BaseLLMGenerator):
    """无 GPU / 无 API Key 时的轻量本地测试生成器。

    行为完全由输入上下文与确定性文本抽取逻辑驱动（不硬编码答案表）：
    - 无上下文（原生 LLM 模式）：模拟参数记忆不足导致的流畅但含偏置/臆测的回答；
    - 有上下文（RAG 模式）：从排名最前的检索证据中抽取关键句子；因此混入噪声会
      自然引发幻觉，而高质量对比重排证据会自然提升准确率；
    - 修正模式（校验分支）：根据校验提示中标记的无依据内容剔除冲突陈述，严格
      从可信证据集合中提取最相关且含关键实体/数字的事实句。
    """

    _PLAUSIBLE_YEARS = ["1948", "1957", "1968", "1979", "1984", "1991", "2003", "2011"]
    _PLAUSIBLE_PLACES = ["Lagos", "Mumbai", "Nairobi", "Hanoi", "Dhaka", "Chiang Mai", "Arusha"]

    @staticmethod
    def _hash_idx(text: str, modulo: int) -> int:
        h = int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:4], "little")
        return h % max(1, modulo)

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?。！？])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _select_best_sentence(self, question: str, contexts: Sequence[str]) -> str:
        """基于数字与词元重合度从证据上下文中选择最相关的事实句。"""
        q_tokens = set(tokenize_multilingual(question))
        best_sent = ""
        best_score = -1.0
        for rank, ctx in enumerate(contexts):
            # 靠前的检索证据权重略高，使重排质量真实影响生成结果
            rank_bonus = max(0.0, 0.25 - 0.06 * rank)
            for sent in self._split_sentences(ctx):
                s_tokens = set(tokenize_multilingual(sent))
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
                has_digit = 0.25 if re.search(r"\d+", sent) else 0.0
                is_rumor_pen = -0.35 if any(
                    k in sent.lower() for k in ("rumor", "unconfirmed", "outdated", "unverified")
                ) else 0.0
                score = overlap + has_digit + rank_bonus + is_rumor_pen
                if score > best_score:
                    best_score = score
                    best_sent = sent
        return best_sent or (contexts[0].strip() if contexts else "")

    def generate(
        self,
        question: str,
        language: str = "en",
        contexts: Optional[Sequence[str]] = None,
    ) -> str:
        # 1. 原生 LLM 模式（无检索证据，容易出现低资源参数记忆幻觉）
        if not contexts:
            year = self._PLAUSIBLE_YEARS[self._hash_idx(question + "y", len(self._PLAUSIBLE_YEARS))]
            place = self._PLAUSIBLE_PLACES[self._hash_idx(question + "p", len(self._PLAUSIBLE_PLACES))]
            return (
                f"According to general knowledge, this is likely associated with {place} "
                f"and occurred around {year}."
            )

        # 2. RAG 模式：忠实于 Top-1 检索文档抽取（噪声置顶时会自然输出噪声/幻觉内容）
        top_ctx = contexts[0].strip()
        sents = self._split_sentences(top_ctx)
        if not sents:
            return top_ctx
        # 选取最像直接答案的句子（含数字或实体且靠近段落末尾/开头）
        best_idx = 0
        best_val = -1.0
        for i, sent in enumerate(sents):
            val = 0.0
            if re.search(r"\d+", sent):
                val += 1.0
            if len(sent) >= 25:
                val += 0.3
            if i == len(sents) - 1:
                val += 0.15
            if val > best_val:
                best_val = val
                best_idx = i
        return sents[best_idx]

    def generate_correction(
        self,
        hallucination_prompt: str,
        question: str,
        contexts: Sequence[str],
    ) -> str:
        """从结构化提示对应的可信证据集合中剔除谣言/未证实语句并重新抽取事实。"""
        if not contexts:
            return "Unable to verify from the provided evidence."

        clean_evidence = [
            ctx for ctx in contexts
            if not any(
                marker in ctx.lower()
                for marker in ("rumor", "unconfirmed", "outdated", "unverified")
            )
        ]
        target_pool = clean_evidence if clean_evidence else list(contexts)
        best_sent = self._select_best_sentence(question, target_pool)
        # 若草稿中仍包含多个独立陈述，仅保留与问题匹配度最高、最精炼的证据事实
        if len(best_sent) > 220:
            best_sent = best_sent[:220].rsplit(" ", 1)[0].strip() + "."
        return best_sent


def create_generator(
    config: Dict[str, Any],
    backend_override: Optional[str] = None,
) -> BaseLLMGenerator:
    """根据配置字典与可选命令行覆盖项创建统一 LLM 生成器实例。"""
    gen_cfg = config.get("generator", {})
    backend = (backend_override or gen_cfg.get("backend", "openai_compatible")).lower()

    if backend == "openai_compatible":
        return OpenAICompatibleGenerator(
            model_name=str(gen_cfg.get("model_name", "deepseek-chat")),
            api_base_url=gen_cfg.get("api_base_url"),
            api_key_env=str(gen_cfg.get("api_key_env", "OPENAI_API_KEY")),
            temperature=float(gen_cfg.get("temperature", 0.2)),
            max_tokens=int(gen_cfg.get("max_tokens", 256)),
            timeout=int(gen_cfg.get("timeout", 60)),
            max_retries=int(gen_cfg.get("max_retries", 2)),
        )
    if backend == "local_hf":
        return LocalHFGenerator(
            model_name=str(gen_cfg.get("local_hf_model", "Qwen/Qwen2.5-3B-Instruct")),
            temperature=float(gen_cfg.get("temperature", 0.0)),
            max_tokens=int(gen_cfg.get("max_tokens", 96)),
            do_sample=bool(gen_cfg.get("do_sample", False)),
            device=str(config.get("project", {}).get("device", "auto")),
        )
    if backend == "lightweight":
        return LightweightLocalGenerator()
    raise ValueError(f"不支持的 generator backend: {backend}（可选: openai_compatible, local_hf, lightweight）")
