"""低资源多语言 QA 数据集加载与可控噪声知识库构造模块。

优先支持通过 HuggingFace Datasets 轻量加载 `tydiqa`（secondary_task）与 `xquad`，
同时提供 `--demo_mode` 离线多语言演示数据集，覆盖斯瓦希里语、泰卢固语、孟加拉语、
泰语、越南语等低资源语言查询及其跨语言参考文档，用于 CI / 无网环境自检。
"""

from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# XQuAD 语言名到 HuggingFace 配置代码的映射
XQUAD_LANG_MAP: Dict[str, str] = {
    "arabic": "ar",
    "ar": "ar",
    "german": "de",
    "de": "de",
    "greek": "el",
    "el": "el",
    "english": "en",
    "en": "en",
    "spanish": "es",
    "es": "es",
    "hindi": "hi",
    "hi": "hi",
    "russian": "ru",
    "ru": "ru",
    "thai": "th",
    "th": "th",
    "turkish": "tr",
    "tr": "tr",
    "vietnamese": "vi",
    "vi": "vi",
    "chinese": "zh",
    "zh": "zh",
    "romanian": "ro",
    "ro": "ro",
}


@dataclass
class Document:
    """知识库中的单条参考文档。"""

    doc_id: str
    text: str
    language: str
    is_noise: bool = False
    source: str = "clean"
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class QASample:
    """单条低资源多语言问答样本。"""

    sample_id: str
    question: str
    answers: List[str]
    language: str
    gold_doc_id: str
    gold_context: str


@dataclass
class DatasetBundle:
    """封装问答样本、含噪声知识库以及原始文档映射。"""

    samples: List[QASample]
    corpus: List[Document]
    doc_map: Dict[str, Document]
    noise_ratio: float
    dataset_name: str
    is_demo: bool = False


# 无关多语言噪声池（模拟现实 RAG 知识库中混入的跨领域干扰文档）
_NOISE_TEMPLATES: List[Tuple[str, str]] = [
    (
        "swahili",
        "Mapishi ya pilau ya pwani huhitaji mchele wa basmati, viungo kama mdalasini, "
        "iliki, na karafuu, pamoja na vitunguu vilivyokaangwa kwa muda wa dakika 40.",
    ),
    (
        "en",
        "Modern ceramic glazes use silica and alumina fired at temperatures around 1280 "
        "degrees Celsius to achieve waterproof stoneware finishes.",
    ),
    (
        "en",
        "The regional amateur chess federation announced its autumn round-robin tournament "
        "schedule featuring 16 local clubs and rapid 15-minute time controls.",
    ),
    (
        "zh",
        "咖啡豆的浅度烘焙通常保留更多果酸与花香风味，建议手冲水温控制在 92 摄氏度，"
        "粉水比约为 1:15，萃取时间约 140 秒。",
    ),
    (
        "en",
        "Indoor monstera plants thrive in bright indirect sunlight and should be watered "
        "only when the top 3 centimeters of potting soil feel completely dry.",
    ),
    (
        "telugu",
        "వంటగదిలో మసాలా దినుసులను గాలి చొరబడని డబ్బాలలో నిల్వ చేయడం వల్ల వాటి సువాసన "
        "మరియు రుచి 6 నెలల వరకు తాజాగా ఉంటాయి.",
    ),
    (
        "bengali",
        "বাগান করার জন্য দোআঁশ মাটি সবচেয়ে উপযোগী এবং সপ্তাহে ২ বার হালকা সেচ দিলে "
        "গাছের শিকড় সুস্থ ও সবল থাকে।",
    ),
    (
        "thai",
        "การดูแลตู้ปลาน้ำจืดควรเปลี่ยนน้ำประมาณร้อยละ 25 ทุกสัปดาห์และรักษาอุณหภูมิ "
        "ให้อยู่ในช่วง 24 ถึง 28 องศาเซลเซียส",
    ),
    (
        "vietnamese",
        "Lễ hội thả diều truyền thống thường được tổ chức vào tháng 4 hằng năm tại "
        "các bãi biển thoáng gió với hơn 50 đội tham gia trình diễn.",
    ),
    (
        "en",
        "Standard bicycle tire pressure for commuting road bikes ranges between 65 and "
        "85 PSI depending on rider weight and tire width of 28 millimeters.",
    ),
    (
        "zh",
        "冬季跑步热身建议持续 10 分钟，包含动态拉伸与慢跑激活，以降低小腿肌肉拉伤风险，"
        "室外气温低于 5 度时应注意分层保暖。",
    ),
    (
        "en",
        "Acoustic foam panels primarily absorb mid-to-high frequency reflections above "
        "500 Hz and help reduce echo inside small home recording studios.",
    ),
]


def _perturb_numbers_for_hard_noise(text: str, rng: random.Random) -> str:
    """对文档中的年份或数字做扰动，构造更具欺骗性的硬负样本噪声。"""

    def _replace_num(match: re.Match[str]) -> str:
        raw = match.group(0)
        val = int(raw)
        if 1000 <= val <= 2030:
            delta = rng.choice([-47, -23, -12, 11, 29, 53])
            return str(max(1000, min(2099, val + delta)))
        if val >= 10:
            delta = rng.choice([-15, -7, 9, 17, 31])
            return str(max(1, val + delta))
        delta = rng.choice([1, 2, 3])
        return str(val + delta)

    perturbed = re.sub(r"\d+", _replace_num, text)
    if perturbed == text:
        perturbed = f"[Unverified archive note] {text} Updated figure: {rng.randint(1965, 2024)}."
    return perturbed


def inject_noise_documents(
    clean_docs: Sequence[Document],
    noise_ratio: float,
    seed: int = 42,
) -> List[Document]:
    """向干净知识库中按可控比例注入无关噪声与数字扰动硬负样本。

    参数 `noise_ratio` 表示噪声文档占最终知识库总量的比例，取值范围为 [0.0, 0.9)。
    例如 `clean_docs` 有 18 条、`noise_ratio=0.4` 时，将注入 12 条噪声文档，总计 30 条。
    """
    if not 0.0 <= noise_ratio < 0.95:
        raise ValueError(f"noise_ratio 必须位于 [0.0, 0.95) 范围内，当前值: {noise_ratio}")

    rng = random.Random(seed)
    corpus: List[Document] = [
        Document(
            doc_id=d.doc_id,
            text=d.text,
            language=d.language,
            is_noise=False,
            source=d.source,
            metadata=dict(d.metadata),
        )
        for d in clean_docs
    ]

    if noise_ratio == 0.0 or not corpus:
        return corpus

    num_clean = len(corpus)
    num_noise = int(round(num_clean * noise_ratio / (1.0 - noise_ratio)))
    num_noise = max(1, num_noise)

    for idx in range(num_noise):
        # 约 35% 生成带数字/事实扰动的硬负样本噪声，约 65% 为跨领域无关噪声
        if idx % 3 == 0 and corpus:
            base_doc = corpus[rng.randrange(num_clean)]
            noisy_text = _perturb_numbers_for_hard_noise(base_doc.text, rng)
            # 替换部分显著实词前缀，降低表面重合同时保留迷惑性
            prefix = rng.choice(
                [
                    "Historical rumor correction: ",
                    "Unconfirmed blog report: ",
                    "Outdated draft summary: ",
                ]
            )
            doc = Document(
                doc_id=f"noise_hard_{idx:03d}",
                text=prefix + noisy_text,
                language=base_doc.language,
                is_noise=True,
                source="hard_noise",
                metadata={"derived_from": base_doc.doc_id},
            )
        else:
            lang, template = _NOISE_TEMPLATES[idx % len(_NOISE_TEMPLATES)]
            variation = "" if idx < len(_NOISE_TEMPLATES) else f" (Ref note #{idx + 1})"
            doc = Document(
                doc_id=f"noise_ood_{idx:03d}",
                text=template + variation,
                language=lang,
                is_noise=True,
                source="ood_noise",
                metadata={"template_index": str(idx % len(_NOISE_TEMPLATES))},
            )
        corpus.append(doc)

    rng.shuffle(corpus)
    return corpus


def _demo_records() -> List[Dict[str, object]]:
    """构造 18 条真实感多语言低资源问答演示记录。

    Query 使用斯瓦希里语/泰卢固语/孟加拉语/泰语/越南语等低资源语言，
    参考文档采用跨语言（英文/中文/原生语言混合）事实段落，用于离线验证
    对比式跨语言编码、噪声过滤与事实一致性校验能力。
    """
    return [
        {
            "id": "sw_001",
            "language": "swahili",
            "question": "Mji mkuu wa Tanzania ni upi na ulitangazwa mwaka gani?",
            "answers": ["Dodoma", "1996"],
            "context": (
                "Dodoma is the official capital city of Tanzania. "
                "Tanzania relocated its capital designation from Dar es Salaam to Dodoma in 1996."
            ),
            "context_lang": "en",
        },
        {
            "id": "sw_002",
            "language": "swahili",
            "question": "Mlima Kilimanjaro una urefu wa mita ngapi?",
            "answers": ["5895", "5,895 meters"],
            "context": (
                "Mount Kilimanjaro is the highest mountain in Africa, located in northeastern Tanzania. "
                "Its Uhuru Peak stands at an elevation of 5895 meters above sea level."
            ),
            "context_lang": "en",
        },
        {
            "id": "sw_003",
            "language": "swahili",
            "question": "Ziwa Victoria linapakana na nchi zipi tatu?",
            "answers": ["Tanzania", "Uganda", "Kenya"],
            "context": (
                "Lake Victoria is the largest lake in Africa by area. "
                "The lake borders three East African countries: Tanzania, Uganda, and Kenya."
            ),
            "context_lang": "en",
        },
        {
            "id": "sw_004",
            "language": "swahili",
            "question": "Kenya ilipata uhuru wake mwaka gani?",
            "answers": ["1963"],
            "context": (
                "Kenya gained independence from British colonial rule on December 12, 1963, "
                "with Jomo Kenyatta becoming the first prime minister."
            ),
            "context_lang": "en",
        },
        {
            "id": "te_001",
            "language": "telugu",
            "question": "భారతదేశ రాజధాని న్యూఢిల్లీ ఏ సంవత్సరంలో ప్రారంభించబడింది?",
            "answers": ["1931", "New Delhi"],
            "context": (
                "New Delhi is the capital city of India. "
                "It was officially inaugurated as the capital in February 1931 after construction began in 1911."
            ),
            "context_lang": "en",
        },
        {
            "id": "te_002",
            "language": "telugu",
            "question": "చార్మినార్ హైదరాబాద్‌లో ఎప్పుడు నిర్మించబడింది?",
            "answers": ["1591", "Muhammad Quli Qutb Shah"],
            "context": (
                "Charminar is a historic monument located in Hyderabad, India. "
                "It was constructed in 1591 by Muhammad Quli Qutb Shah to mark the founding of the city."
            ),
            "context_lang": "en",
        },
        {
            "id": "te_003",
            "language": "telugu",
            "question": "ఇస్రో ప్రధాన కార్యాలయం ఏ నగరంలో ఉంది?",
            "answers": ["Bengaluru", "Bangalore"],
            "context": (
                "The Indian Space Research Organisation (ISRO) was founded in 1969. "
                "ISRO headquarters is located in Bengaluru, Karnataka, India."
            ),
            "context_lang": "en",
        },
        {
            "id": "te_004",
            "language": "telugu",
            "question": "గోదావరి నది పొడవు సుమారు ఎన్ని కిలోమీటర్లు?",
            "answers": ["1465", "1465 kilometers"],
            "context": (
                "The Godavari River is the second longest river in India after the Ganga. "
                "Its total length is approximately 1465 kilometers from Maharashtra to the Bay of Bengal."
            ),
            "context_lang": "en",
        },
        {
            "id": "bn_001",
            "language": "bengali",
            "question": "বাংলাদেশের স্বাধীনতা দিবস কবে এবং কোন সালে স্বাধীনতা লাভ করে?",
            "answers": ["1971", "March 26"],
            "context": (
                "Bangladesh Independence Day is observed on March 26 each year. "
                "Bangladesh declared independence in 1971 during the Liberation War."
            ),
            "context_lang": "en",
        },
        {
            "id": "bn_002",
            "language": "bengali",
            "question": "রবীন্দ্রনাথ ঠাকুর কোন সালে সাহিত্যে নোবেল পুরস্কার পান?",
            "answers": ["1913", "Gitanjali"],
            "context": (
                "Rabindranath Tagore won the Nobel Prize in Literature in 1913 for his poetry "
                "collection Gitanjali, becoming the first non-European laureate."
            ),
            "context_lang": "en",
        },
        {
            "id": "bn_003",
            "language": "bengali",
            "question": "সুন্দরবন কোন দুটি দেশে বিস্তৃত?",
            "answers": ["Bangladesh", "India"],
            "context": (
                "The Sundarbans is the largest mangrove forest in the world. "
                "It spans the coastal delta shared by Bangladesh and India."
            ),
            "context_lang": "en",
        },
        {
            "id": "bn_004",
            "language": "bengali",
            "question": "পদ্মা সেতুর দৈর্ঘ্য কত কিলোমিটার?",
            "answers": ["6.15", "6.15 kilometers"],
            "context": (
                "The Padma Bridge is a multi-purpose road-rail bridge across the Padma River in Bangladesh. "
                "The main bridge spans 6.15 kilometers and opened to traffic in 2022."
            ),
            "context_lang": "en",
        },
        {
            "id": "th_001",
            "language": "thai",
            "question": "กรุงเทพมหานครก่อตั้งขึ้นในปี ค.ศ. ใด?",
            "answers": ["1782", "Rama I"],
            "context": (
                "Bangkok was established as the capital of Siam in 1782 by King Rama I. "
                "The city is situated along the Chao Phraya River delta."
            ),
            "context_lang": "en",
        },
        {
            "id": "th_002",
            "language": "thai",
            "question": "ยอดดอยอินทนนท์มีความสูงกี่เมตร?",
            "answers": ["2565", "2565 meters"],
            "context": (
                "Doi Inthanon is the highest peak in Thailand, located in Chiang Mai province. "
                "Its summit reaches 2565 meters above sea level."
            ),
            "context_lang": "en",
        },
        {
            "id": "th_003",
            "language": "thai",
            "question": "แม่น้ำโขงไหลผ่านประเทศไทยเป็นระยะทางประมาณกี่กิโลเมตร?",
            "answers": ["4350", "Mekong"],
            "context": (
                "The Mekong River is a major trans-boundary river in Southeast Asia with a total length "
                "of about 4350 kilometers flowing through China, Myanmar, Laos, Thailand, Cambodia, and Vietnam."
            ),
            "context_lang": "en",
        },
        {
            "id": "vi_001",
            "language": "vietnamese",
            "question": "Vịnh Hạ Long được UNESCO công nhận là Di sản Thiên nhiên Thế giới năm nào?",
            "answers": ["1994", "Ha Long Bay"],
            "context": (
                "Ha Long Bay in northern Vietnam is famous for its limestone karsts and emerald waters. "
                "UNESCO first inscribed Ha Long Bay as a World Heritage Site in 1994."
            ),
            "context_lang": "en",
        },
        {
            "id": "vi_002",
            "language": "vietnamese",
            "question": "Đỉnh Fansipan ở Việt Nam cao bao nhiêu mét?",
            "answers": ["3143", "3143 meters"],
            "context": (
                "Fansipan is the highest mountain in Vietnam and Indochina, known as the Roof of Indochina. "
                "Its peak stands at 3143 meters in Lao Cai province."
            ),
            "context_lang": "en",
        },
        {
            "id": "vi_003",
            "language": "vietnamese",
            "question": "Thành phố Hồ Chí Minh nằm bên bờ con sông nào?",
            "answers": ["Saigon River"],
            "context": (
                "Ho Chi Minh City is the largest metropolis in Vietnam by population. "
                "The city developed along the banks of the Saigon River in southern Vietnam."
            ),
            "context_lang": "en",
        },
    ]


class LowResourceQADatasetLoader:
    """统一管理真实 HuggingFace 数据集加载与 `--demo_mode` 离线数据构造。"""

    def __init__(
        self,
        dataset_name: str = "tydiqa",
        hf_config: str = "secondary_task",
        languages: Optional[Sequence[str]] = None,
        max_samples: int = 60,
        noise_ratio: float = 0.4,
        seed: int = 42,
        demo_mode: bool = False,
    ) -> None:
        self.dataset_name = dataset_name.lower()
        self.hf_config = hf_config
        self.languages = [lang.lower() for lang in (languages or ["swahili", "telugu", "bengali"])]
        self.max_samples = max_samples
        self.noise_ratio = noise_ratio
        self.seed = seed
        self.demo_mode = demo_mode

    def load(self) -> DatasetBundle:
        """按配置加载数据集；若开启 `demo_mode` 则加载内置离线演示集。"""
        if self.demo_mode:
            return self.load_demo_dataset()
        if self.dataset_name == "tydiqa":
            return self._load_tydiqa()
        if self.dataset_name == "xquad":
            return self._load_xquad()
        raise ValueError(f"不支持的数据集名称: {self.dataset_name}（可选: tydiqa, xquad）")

    def load_demo_dataset(self) -> DatasetBundle:
        """加载内置 18 条跨语言低资源 QA 演示数据并注入可控比例噪声文档。"""
        records = _demo_records()
        rng = random.Random(self.seed)
        if self.max_samples < len(records):
            selected = list(records)
            rng.shuffle(selected)
            records = selected[: self.max_samples]

        clean_docs: List[Document] = []
        samples: List[QASample] = []
        for idx, rec in enumerate(records):
            doc_id = f"doc_{rec['id']}"
            context = str(rec["context"])
            context_lang = str(rec.get("context_lang", "en"))
            clean_docs.append(
                Document(
                    doc_id=doc_id,
                    text=context,
                    language=context_lang,
                    is_noise=False,
                    source="demo_gold",
                    metadata={"sample_id": str(rec["id"]), "query_lang": str(rec["language"])},
                )
            )
            samples.append(
                QASample(
                    sample_id=str(rec["id"]) if "id" in rec else f"demo_{idx:03d}",
                    question=str(rec["question"]),
                    answers=[str(a) for a in rec["answers"]],
                    language=str(rec["language"]),
                    gold_doc_id=doc_id,
                    gold_context=context,
                )
            )

        corpus = inject_noise_documents(clean_docs, noise_ratio=self.noise_ratio, seed=self.seed)
        doc_map = {doc.doc_id: doc for doc in corpus}
        return DatasetBundle(
            samples=samples,
            corpus=corpus,
            doc_map=doc_map,
            noise_ratio=self.noise_ratio,
            dataset_name="demo_multilingual_qa",
            is_demo=True,
        )

    def _load_tydiqa(self) -> DatasetBundle:
        """从官方标准 Parquet 仓库加载 TyDi QA (secondary_task / validation) 低资源子集。"""
        from datasets import load_dataset

        repo = "google-research-datasets/tydiqa"
        try:
            ds = load_dataset(repo, self.hf_config, split="validation")
        except Exception as exc:
            raise RuntimeError(
                f"无法从 HuggingFace Parquet 仓库 {repo} (config={self.hf_config}) 加载 tydiqa 数据集。"
                "请检查网络连接，或使用 --demo_mode 进行离线自检。"
            ) from exc

        target_langs = [lang.lower() for lang in self.languages]
        target_set = set(target_langs)
        buckets: Dict[str, List[Dict[str, object]]] = {lang: [] for lang in target_langs}

        for row in ds:
            row_id = str(row.get("id", ""))
            # TyDi QA 的 id 前缀直接标识语言名，如 "swahili-..."
            lang = row_id.split("-", 1)[0].lower() if "-" in row_id else str(row.get("language", "unknown")).lower()
            if target_set and lang not in target_set:
                continue

            answers_raw = row.get("answers", {})
            answer_texts = [t.strip() for t in answers_raw.get("text", []) if t and t.strip()]
            context = str(row.get("context", "")).strip()
            question = str(row.get("question", "")).strip()
            if not answer_texts or not context or not question:
                continue

            buckets.setdefault(lang, []).append(
                {
                    "id": row_id,
                    "lang": lang,
                    "question": question,
                    "answers": list(dict.fromkeys(answer_texts)),
                    "context": context,
                }
            )

        rng = random.Random(self.seed)
        for items in buckets.values():
            rng.shuffle(items)

        # 按语言轮询均衡采样，保证主实验 (100) 与噪声扫描 (60) 都均匀覆盖各低资源语言
        selected_rows: List[Dict[str, object]] = []
        ordered_langs = [lang for lang in target_langs if buckets.get(lang)] or list(buckets.keys())
        pos = {lang: 0 for lang in ordered_langs}
        while len(selected_rows) < self.max_samples:
            added_this_round = False
            for lang in ordered_langs:
                idx = pos[lang]
                lang_items = buckets[lang]
                if idx < len(lang_items):
                    selected_rows.append(lang_items[idx])
                    pos[lang] = idx + 1
                    added_this_round = True
                    if len(selected_rows) >= self.max_samples:
                        break
            if not added_this_round:
                break

        if not selected_rows:
            raise RuntimeError(f"在 {repo} 中未筛选到目标语言 {self.languages} 的有效样本。")

        clean_docs: List[Document] = []
        ctx_to_doc_id: Dict[str, str] = {}
        samples: List[QASample] = []
        for item in selected_rows:
            context = str(item["context"])
            lang = str(item["lang"])
            row_id = str(item["id"])
            # 相同段落复用同一个 doc_id，避免知识库出现重复干净文档干扰检索评测
            if context in ctx_to_doc_id:
                doc_id = ctx_to_doc_id[context]
            else:
                doc_id = f"tydi_doc_{len(clean_docs):04d}"
                ctx_to_doc_id[context] = doc_id
                clean_docs.append(
                    Document(
                        doc_id=doc_id,
                        text=context,
                        language=lang,
                        is_noise=False,
                        source="tydiqa_gold",
                        metadata={"sample_id": row_id},
                    )
                )
            samples.append(
                QASample(
                    sample_id=row_id or f"tydi_{len(samples):04d}",
                    question=str(item["question"]),
                    answers=list(item["answers"]),  # type: ignore[arg-type]
                    language=lang,
                    gold_doc_id=doc_id,
                    gold_context=context,
                )
            )

        corpus = inject_noise_documents(clean_docs, noise_ratio=self.noise_ratio, seed=self.seed)
        doc_map = {doc.doc_id: doc for doc in corpus}
        return DatasetBundle(
            samples=samples,
            corpus=corpus,
            doc_map=doc_map,
            noise_ratio=self.noise_ratio,
            dataset_name="tydiqa",
            is_demo=False,
        )

    def _load_xquad(self) -> DatasetBundle:
        """从官方标准 Parquet 仓库 `google/xquad` 轻量加载多语言验证集。"""
        from datasets import load_dataset

        repo = "google/xquad"
        clean_docs: List[Document] = []
        ctx_to_doc_id: Dict[str, str] = {}
        samples: List[QASample] = []
        rng = random.Random(self.seed)
        per_lang_cap = max(1, (self.max_samples + max(1, len(self.languages)) - 1) // max(1, len(self.languages)))

        for lang in self.languages:
            code = XQUAD_LANG_MAP.get(lang, lang)
            cfg_name = f"xquad.{code}"
            try:
                ds = load_dataset(repo, cfg_name, split="validation")
            except Exception as exc:
                raise RuntimeError(
                    f"无法从官方 Parquet 仓库 {repo} 加载子集 {cfg_name}，请检查网络或使用 --demo_mode。"
                ) from exc

            indices = list(range(len(ds)))
            rng.shuffle(indices)
            count = 0
            for idx in indices:
                row = ds[idx]
                answers_raw = row.get("answers", {})
                answer_texts = [t.strip() for t in answers_raw.get("text", []) if t and t.strip()]
                context = str(row.get("context", "")).strip()
                question = str(row.get("question", "")).strip()
                if not answer_texts or not context or not question:
                    continue

                if context in ctx_to_doc_id:
                    doc_id = ctx_to_doc_id[context]
                else:
                    doc_id = f"xquad_doc_{code}_{len(clean_docs):04d}"
                    ctx_to_doc_id[context] = doc_id
                    clean_docs.append(
                        Document(
                            doc_id=doc_id,
                            text=context,
                            language=code,
                            is_noise=False,
                            source="xquad_gold",
                            metadata={"sample_id": str(row.get("id", ""))},
                        )
                    )
                samples.append(
                    QASample(
                        sample_id=str(row.get("id", f"xquad_{code}_{count:04d}")),
                        question=question,
                        answers=list(dict.fromkeys(answer_texts)),
                        language=code,
                        gold_doc_id=doc_id,
                        gold_context=context,
                    )
                )
                count += 1
                if count >= per_lang_cap or len(samples) >= self.max_samples:
                    break
            if len(samples) >= self.max_samples:
                break

        if not samples:
            raise RuntimeError(f"在 {repo} 中未加载到语言 {self.languages} 的有效样本。")

        corpus = inject_noise_documents(clean_docs, noise_ratio=self.noise_ratio, seed=self.seed)
        doc_map = {doc.doc_id: doc for doc in corpus}
        return DatasetBundle(
            samples=samples,
            corpus=corpus,
            doc_map=doc_map,
            noise_ratio=self.noise_ratio,
            dataset_name="xquad",
            is_demo=False,
        )


def dry_run_check(
    dataset_name: str = "tydiqa",
    hf_config: str = "secondary_task",
    languages: Optional[Sequence[str]] = None,
    limit: int = 5,
) -> Dict[str, object]:
    """流式校验官方 Parquet 数据集仓库、配置名与字段结构（不下载完整数据集）。"""
    from datasets import get_dataset_config_names, load_dataset

    name = dataset_name.lower()
    if name == "tydiqa":
        repo = "google-research-datasets/tydiqa"
        cfg = hf_config
    elif name == "xquad":
        repo = "google/xquad"
        first_lang = (languages or ["th"])[0].lower()
        code = XQUAD_LANG_MAP.get(first_lang, first_lang)
        cfg = f"xquad.{code}"
    else:
        raise ValueError(f"不支持的数据集名称: {dataset_name}")

    configs = get_dataset_config_names(repo)
    if cfg not in configs:
        raise RuntimeError(f"配置 {cfg} 不在 {repo} 可用配置列表中: {configs}")

    ds_stream = load_dataset(repo, cfg, split="validation", streaming=True)
    required_fields = {"id", "context", "question", "answers"}
    samples_preview: List[Dict[str, object]] = []
    for i, row in enumerate(ds_stream):
        keys = set(row.keys())
        missing = required_fields - keys
        if missing:
            raise RuntimeError(f"数据集 {repo}/{cfg} 缺少必要字段: {sorted(missing)}")
        answers_obj = row.get("answers", {})
        if not isinstance(answers_obj, dict) or "text" not in answers_obj:
            raise RuntimeError(f"数据集 {repo}/{cfg} 的 answers 字段结构异常: {answers_obj}")
        samples_preview.append(
            {
                "id": str(row.get("id", "")),
                "question_preview": str(row.get("question", ""))[:60],
                "num_answers": len(answers_obj.get("text", [])),
            }
        )
        if i + 1 >= limit:
            break

    return {
        "repo": repo,
        "config": cfg,
        "available_configs": configs,
        "checked_rows": len(samples_preview),
        "preview": samples_preview,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="低资源多语言 QA 数据集加载自检工具")
    parser.add_argument("--demo_mode", action="store_true", help="使用内置离线演示数据集进行快速自检")
    parser.add_argument("--dry_run", action="store_true", help="流式检查官方 Parquet 数据集前 5 条元数据与字段")
    parser.add_argument("--dataset", default="tydiqa", choices=["tydiqa", "xquad"], help="真实数据集名称")
    parser.add_argument("--hf_config", default="secondary_task", help="TyDi QA HuggingFace 配置名")
    parser.add_argument("--max_samples", type=int, default=18, help="最大加载样本数")
    parser.add_argument("--noise_ratio", type=float, default=0.4, help="噪声文档注入比例 [0.0, 0.95)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if args.dry_run:
        report = dry_run_check(dataset_name=args.dataset, hf_config=args.hf_config, limit=5)
        print(
            f"[DryRun OK] repo={report['repo']} | config={report['config']} | "
            f"checked_rows={report['checked_rows']} | configs={report['available_configs']}"
        )
        for item in report["preview"]:  # type: ignore[union-attr]
            print(f"  - id={item['id']} | answers={item['num_answers']} | q={item['question_preview']}")
        return

    loader = LowResourceQADatasetLoader(
        dataset_name=args.dataset,
        hf_config=args.hf_config,
        max_samples=args.max_samples,
        noise_ratio=args.noise_ratio,
        seed=args.seed,
        demo_mode=args.demo_mode,
    )
    bundle = loader.load()
    num_noise = sum(1 for d in bundle.corpus if d.is_noise)
    print(
        f"[Dataset] {bundle.dataset_name} (demo={bundle.is_demo}) | "
        f"samples={len(bundle.samples)} | corpus={len(bundle.corpus)} "
        f"(clean={len(bundle.corpus) - num_noise}, noise={num_noise}, ratio={num_noise / max(1, len(bundle.corpus)):.2%})"
    )
    if bundle.samples:
        s0 = bundle.samples[0]
        print(f"  示例[{s0.language}] Q: {s0.question}")
        print(f"  参考答案: {s0.answers}")


if __name__ == "__main__":
    _main()
