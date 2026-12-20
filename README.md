# 面向低资源语言的大模型幻觉抑制 —— 基于对比式检索增强的文本生成方案

> 课程作业完整可运行工程：针对低资源语言（Swahili、Telugu、Bengali、Thai、Vietnamese 等）在检索增强生成（RAG）中因**跨语言语义鸿沟**与**知识库噪声干扰**引发的大模型幻觉问题，设计并实现了一套集**双语对比语义编码、InfoNCE 对比式重排与噪声过滤、事实一致性校验修正闭环**于一体的可复现 Python 框架。

---

## 一、项目背景

大语言模型在低资源语言上常面临两类核心幻觉诱因：
1. **参数知识稀疏**：原生 LLM 对低资源语言事实覆盖不足，容易“自信臆测”错误的年份、实体或地点；
2. **传统单语 RAG 脆弱性**：基于词面匹配的普通单语检索难以跨越低资源查询与高资源证据之间的语义鸿沟，且当知识库混入无关噪声或数字扰动文档时，误召回噪声会直接诱导生成幻觉。

本项目通过以下三个核心模块联合抑制幻觉：
- **双语对比语义编码器（`src/encoder.py`）**：基于 `intfloat/multilingual-e5-small` 与共享语义空间投影层（`Linear -> LayerNorm -> GELU -> Dropout -> Linear` + L2 归一化）；
- **对比式重排与噪声过滤（`src/reranker.py`）**：构造正样本相关文档、无关噪声与硬负样本，通过 **InfoNCE 对比损失** 微调投影层并执行低置信度噪声过滤；
- **事实一致性校验分支（`src/verifier.py`）**：融合双语语义一致性与词法/数字/实体蕴含得分，定义**事实一致性对比损失（InfoNCE + Margin Ranking）**；当生成回答低于阈值时，生成结构化幻觉警告提示并引导 LLM 迭代修正输出。

---

## 二、系统框架架构

### 2.1 Mermaid 架构图

```mermaid
flowchart LR
    Q["低资源 Query<br/>(Swahili/Telugu/Bengali/Thai/VI)"] --> ENC["双语对比编码器<br/>multilingual-e5-small + 投影层"]
    KB["含噪声多语言知识库<br/>(TyDiQA/XQuAD + 可控噪声)"] --> ENC
    ENC -->|"候选池 Top-N"| RR["对比式重排与噪声过滤<br/>(InfoNCE 微调 + 阈值过滤)"]
    RR -->|"可信证据 Top-K"| GEN["统一 LLM 生成接口<br/>(DeepSeek / Qwen / Gemini)"]
    GEN -->|"草稿回答"| VER["事实一致性校验分支<br/>(语义分 + 词法/数字蕴含核验)"]
    VER -->|"得分 ≥ 阈值"| OUT["低幻觉可信回答"]
    VER -.->|"低于阈值: 结构化幻觉提示"| GEN
```

### 2.2 ASCII 架构简图

```text
  [低资源 Query] ──────┐
                       ▼
  [含噪声多语言库] ─► [双语对比编码器] ─► [对比式重排 & 噪声过滤] ─► [统一 LLM 生成器]
                      (E5-small+投影)       (InfoNCE + 阈值)             │       ▲
                                                                   草稿  ▼       │ 结构化幻觉提示
                                                                [事实一致性校验分支]
                                                                (语义+数字蕴含核验)
                                                                         │ 达标
                                                                         ▼
                                                                   [可信最终回答]
```

---

## 三、项目目录结构

```text
low-resource-contrastive-rag/
├── configs/
│   └── config.yaml              # 统一管理模型、API、Top-K、阈值与随机种子
├── notebooks/
│   └── colab_runner.ipynb       # Google Colab 云端 GPU 一键运行笔记本
├── results/
│   ├── raw/                     # 逐样本预测 JSONL（Git 默认忽略）
│   ├── tables/                  # 汇总指标 CSV（Git 保留提交）
│   └── figures/                 # 300 DPI 高清论文级中文图表（Git 保留提交）
├── scripts/
│   ├── run_experiment.py        # 一键跑完 4 组对比实验 + 噪声鲁棒性扫描
│   └── plot_results.py          # 读取 CSV 生成 4 张中文图表
├── src/
│   ├── dataset.py               # TyDiQA / XQuAD 加载 + 可控噪声注入 + --demo_mode
│   ├── encoder.py               # 双语对比语义编码器（HF E5-small / lightweight）
│   ├── reranker.py              # InfoNCE 对比损失、重排训练、噪声过滤与单语基线
│   ├── verifier.py              # 事实一致性校验、对比损失定义与多轮修正引导
│   ├── generator.py             # 统一 LLM 接口（OpenAI 兼容 API / Qwen2.5 / 轻量测试）
│   └── metrics.py               # 幻觉率、Accuracy/EM/F1、Recall@1/3/5、MRR
├── tests/
│   └── test_pipeline.py         # pytest 全链路单元测试
├── .env.example                 # API 环境变量模板
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 四、环境配置

- 推荐 **Python 3.12**（已验证兼容）

```bash
# 1. 创建虚拟环境（可选）
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 如需调用云端大模型 API（DeepSeek / Qwen / Gemini），复制并填写 .env
cp .env.example .env        # Windows: copy .env.example .env
```

`.env` 示例配置：

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

---

## 五、一键运行步骤

### 5.1 单元测试与离线快速冒烟测试（无需 GPU / API Key）

```bash
pytest -v
python scripts/run_experiment.py --smoke_test --plot
```

### 5.2 正式真实数据实验（Google Colab T4 16GB 推荐配置，预计 25~40 分钟）

推荐使用 [colab_runner.ipynb](notebooks/colab_runner.ipynb)（自动保留 Colab 原生 CUDA 版 PyTorch、挂载 Google Drive、实时落盘与断点续传）：

```bash
# 先做数据集流式干跑检查（不下载完整数据与模型）
python -m src.dataset --dataset tydiqa --dry_run

# Colab T4 本地开源模型 Qwen/Qwen2.5-3B-Instruct（FP16 ≈ 6GB 显存，确定性解码）
python scripts/run_experiment.py \
  --dataset tydiqa \
  --encoder_backend hf \
  --generator_backend local_hf \
  --num_samples 100 \
  --noise_samples 60 \
  --noise_ratio 0.4 \
  --output_dir /content/drive/MyDrive/contrastive_rag_results \
  --resume

# 或使用 OpenAI 兼容 API（如 DeepSeek / Qwen / Gemini）
python scripts/run_experiment.py \
  --dataset tydiqa \
  --encoder_backend hf \
  --generator_backend openai_compatible \
  --num_samples 100 \
  --noise_samples 60 \
  --noise_ratio 0.4 \
  --plot
```

> 说明：在 Colab 中仅打包下载 `raw/` 与 `tables/`（`colab_results.zip`），解压到本地 Windows 项目 `results/` 后运行 `python scripts/plot_results.py` 即可零乱码生成全部 300 DPI 中文图表。

### 5.3 单独重新绘图

```bash
python scripts/plot_results.py
```

### 5.4 数据集加载自检

```bash
python -m src.dataset --demo_mode --noise_ratio 0.4
```

---

## 六、对比损失公式定义

1. **检索对比损失（InfoNCE）**：给定查询嵌入 $q_i$、正样本相关文档嵌入 $d_i^+$、显式噪声/困难负样本 $\{d_{i,j}^-\}_{j=1}^{K}$ 与温度系数 $\tau$：

$$\mathcal{L}_{\mathrm{InfoNCE}} = -\log \frac{\exp(\mathrm{sim}(q_i, d_i^+)/\tau)}{\sum_{b=1}^{B}\exp(\mathrm{sim}(q_i, d_b^+)/\tau) + \sum_{j=1}^{K}\exp(\mathrm{sim}(q_i, d_{i,j}^-)/\tau)}$$

2. **事实一致性对比损失（InfoNCE + Margin Ranking）**：给定证据嵌入 $e_i$、忠实回答嵌入 $y_i^+$ 与幻觉回答嵌入 $y_i^-$：

$$\mathcal{L}_{\mathrm{verify}} = -\log \frac{\exp(\mathrm{sim}(e_i, y_i^+)/\tau_v)}{\exp(\mathrm{sim}(e_i, y_i^+)/\tau_v) + \exp(\mathrm{sim}(e_i, y_i^-)/\tau_v)} + \max\!\left(0,\, m - (\mathrm{sim}(e_i, y_i^+) - \mathrm{sim}(e_i, y_i^-))\right)$$

---

## 七、真实实验结果汇总表（Google Colab T4 GPU）

> **实验配置**：
> - **生成基座模型**：`Qwen/Qwen2.5-3B-Instruct`（FP16，`do_sample=False`，`max_new_tokens=96`，Google Colab T4 16GB GPU）
> - **双语对比编码器**：`intfloat/multilingual-e5-small`（冻结主干，仅训练共享语义空间投影层；InfoNCE 6 轮微调损失由 `0.6728` 降至 `0.0361`）
> - **数据集**：`google-research-datasets/tydiqa`（`secondary_task` / `validation`）；主实验 100 条三语均衡样本（`swahili` 34 / `telugu` 33 / `bengali` 33，噪声比例 `40%`）；噪声鲁棒性扫描 60 条样本（噪声比例 `0% / 20% / 40% / 60%`）

### 7.1 主对比实验结果（`noise_ratio = 0.40`，`n = 100`）

| 实验方案 | 幻觉率 ↓ | 回答准确率 ↑ | F1 ↑ | Recall@1 | Recall@3 | Recall@5 | MRR | 平均一致度 | 修正触发率 | 有效改写率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原生 LLM | 97.0% | 3.0% | 0.016 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0% | 0.0% |
| 普通单语 RAG | 45.0% | 52.0% | 0.367 | 0.700 | 0.850 | 0.930 | 0.783 | 0.774 | 0.0% | 0.0% |
| 对比式 RAG(无校验) | 42.0% | 53.0% | 0.384 | 0.950 | 1.000 | 1.000 | 0.973 | 0.754 | 0.0% | 0.0% |
| 完整对比式 RAG+校验 | **42.0%** | **54.0%** | **0.388** | **0.950** | **1.000** | **1.000** | **0.973** | **0.773** | 21.0% | 8.0% |

### 7.2 噪声鲁棒性扫描结果（`n = 60`）

| 噪声比例 | 方案 | 幻觉率 ↓ | 回答准确率 ↑ | F1 ↑ | Recall@3 | MRR | 修正触发率 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | 原生 LLM | 95.0% | 5.0% | 0.022 | 0.000 | 0.000 | 0.0% |
| 0% | 普通单语 RAG | 31.7% | 65.0% | 0.440 | 0.933 | 0.843 | 0.0% |
| 0% | 对比式 RAG(无校验) | 30.0% | 65.0% | 0.474 | 1.000 | 1.000 | 0.0% |
| 0% | 完整对比式 RAG+校验 | **30.0%** | **65.0%** | **0.478** | **1.000** | **1.000** | 16.7% |
| 20% | 原生 LLM | 95.0% | 5.0% | 0.022 | 0.000 | 0.000 | 0.0% |
| 20% | 普通单语 RAG | 31.7% | 63.3% | 0.468 | 0.933 | 0.843 | 0.0% |
| 20% | 对比式 RAG(无校验) | 38.3% | 58.3% | 0.420 | 1.000 | 0.983 | 0.0% |
| 20% | 完整对比式 RAG+校验 | 40.0% | 56.7% | 0.427 | **1.000** | **0.983** | 23.3% |
| 40% | 原生 LLM | 97.0% | 3.0% | 0.016 | 0.000 | 0.000 | 0.0% |
| 40% | 普通单语 RAG | 45.0% | 52.0% | 0.367 | 0.850 | 0.783 | 0.0% |
| 40% | 对比式 RAG(无校验) | 42.0% | 53.0% | 0.384 | 1.000 | 0.973 | 0.0% |
| 40% | 完整对比式 RAG+校验 | **42.0%** | **54.0%** | **0.388** | **1.000** | **0.973** | 21.0% |
| 60% | 原生 LLM | 95.0% | 5.0% | 0.022 | 0.000 | 0.000 | 0.0% |
| 60% | 普通单语 RAG | 46.7% | 55.0% | 0.402 | 0.900 | 0.832 | 0.0% |
| 60% | 对比式 RAG(无校验) | **33.3%** | **65.0%** | **0.478** | **1.000** | **0.975** | 0.0% |
| 60% | 完整对比式 RAG+校验 | **33.3%** | 63.3% | 0.474 | **1.000** | **0.975** | 20.0% |

> **核心观察**：
> - 对比式重排将 `Recall@1` 从 `70.0%` 大幅提升至 **`95.0%`**，`Recall@3` 达到 **`100.0%`**，`MRR` 从 `0.783` 提升至 **`0.973`**（平均每条过滤 `1.64` 篇噪声文档）。
> - 在 `60%` 极端高噪声下，对比式方案将幻觉率从普通单语 RAG 的 `46.7%` 压低至 **`33.3%`**（**降低 13.4 个百分点**），准确率保持 `63.3%~65.0%`。
> - 事实一致性校验分支在主实验上稳定触发 `21.0%`（21/100）修正，其中 `8.0%` 产生一致度提升的有效改写，平均一致度从 `0.754` 提升至 `0.773`，准确率提升至 `54.0%`（F1 `0.388`）。

生成的 300 DPI 中文论文级图表（位于 `results/figures/`）：
- `framework_arch.png`：系统整体架构流程图
- `hallucination_accuracy.png`：各方案幻觉率 vs 回答准确率对比柱状图
- `retrieval_recall.png`：检索召回率 Recall@1/3/5 与 MRR 对比图
- `noise_robustness.png`：不同噪声比例下的幻觉抑制鲁棒性曲线

---

## 八、Git 托管说明（头哥实践平台）

仓库已配置 `.gitignore`，默认忽略 `__pycache__/`、`.env`、缓存模型权重及 `results/raw/*.jsonl`，同时显式保留 `results/tables/*.csv` 与 `results/figures/*.png`，方便课程评审直接查看实验数据与图表。
