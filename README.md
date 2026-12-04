# MIPE-PoC

商用密码应用安全性评估（密评）的**知识建模与辅助评审原型**：把标准条款编译成可执行的知识单元与判定规则，结合文档 / 图片 / PCAP 证据解析、小模型微调与检索增强，输出「符合 / 不符合 / 证据不足」的辅助结论和可追溯的证据链。

> **这是研究原型，不是生产系统，也不是合规产品。**
> 所有生成的报告都带「仅用于 PoC 技术验证，不得作为正式密评报告」的声明。
> 仓库内的项目编号（`PROJECT-DEMO-001`）、测评对象（`DB-01`~`DB-04`）与证据文档均为合成示例，不含任何真实项目数据。

## 这个原型验证什么

1. **条款可执行化**：把「重要数据存储保密性」这类测评项拆成可判定的对象、检查项、期望值与证据要求，而不是让模型自由生成结论。
2. **证据优先**：判定必须绑定到证据位置（文件哈希 / 工作表单元格 / 页面区域），证据不足时输出「证据不足」而不是猜测。
3. **少样本领域适配**：在 Qwen3-0.6B 上做 CPT → SFT → DPO 三段适配，配合 bge-small-zh 向量检索，观察小模型在垂直领域的可用边界。
4. **人工复核闭环**：模型只产出候选事实与草稿，最终判定经复核队列与冲突分级后由人确认。

## 目录结构

| 路径 | 内容 |
|---|---|
| `app.py` | Streamlit 主界面（项目、对象、证据上传、辅助判定、报告渲染） |
| `app_before_p12_02b.py`、`app_sqlite_backup.py` | P12 重构前与 SQLite 时期的历史版本，保留用于对照 |
| `start_app.sh` | 启动脚本：交互读取数据库密码、连通性检查、拉起 Streamlit |
| `src/rc/` | 22 个核心模块（见下） |
| `scripts/` | P0–P13 阶段脚本，按阶段编号命名 |
| `configs/` | 分阶段冻结的依赖清单（见「环境」） |
| `data/` | 冒烟/训练/评测用的 JSONL，以及公开数据集审计样本 |
| `knowledge_base/` | 知识单元与 Schema 的 JSON，以及早期 SQLite 演示库 |
| `evidence/` | 合成证据：docx / xlsx / pdf / png / pcap，覆盖文档、图像、流量三类解析 |
| `results/` | 各阶段运行结果（JSON 为主，另有 2 份报告 Markdown） |
| `evaluation/p13_v1/` | P13 评测冻结记录（`freeze.json`）与两次对照运行 |
| `outputs/` | 新材料回归的一次输出快照 |
| `logs/` | 环境安装日志 |

`src/rc/` 按职责分组：

- **知识层**：`knowledge_store`、`pg_knowledge_store`、`knowledge_retriever`、`pg_knowledge_retriever`、`pg_embedding_store`、`pg_connection`
- **解析层**：`document_parser`、`image_parser`、`pcap_parser`、`text_evidence_extractor`、`structured_evidence_extractor`、`semantic_evidence_extractor`
- **证据层**：`evidence_pipeline`、`evidence_fusion`、`project_evidence_fusion`、`rag_evidence_adapter`
- **规则与评审**：`rule_engine`、`safe_review`、`review_batch`、`review_workflow`、`assessment_assistant`

## 环境

- Python 3.11
- PostgreSQL + **pgvector**（`embedding vector(512)`，需 `CREATE EXTENSION vector;`）
- 依赖清单按阶段冻结在 `configs/`：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r configs/requirements-before-postgres.txt
pip install "psycopg[binary]" pgvector
```

`requirements-before-postgres.txt` 是 Postgres 迁移前最完整的一份清单；`requirements-poc-final.txt` 为空文件，最终环境未单独固化，保留原样作为演进记录。

数据库连接参数在 `src/pg_connection.py`：`127.0.0.1:5432`、库 `mipe_knowledge`、用户 `mipe_app`，**密码只从环境变量 `MIPE_PG_PASSWORD` 读取**，未在仓库中出现任何凭据。

启动：

```bash
export MIPE_PG_PASSWORD=...   # 或直接运行 start_app.sh，按提示交互输入
bash start_app.sh
```

## 模型权重（不在仓库内）

仓库不含任何模型权重。原型引用的本地模型：

| 角色 | 路径（原工作区） | 说明 |
|---|---|---|
| 基座 | `models/base/Qwen3-0.6B` | Qwen3 0.6B |
| 适配器 | `models/checkpoints/M1_cpt_adapter` | CPT 阶段 LoRA |
| 适配器 | `models/checkpoints/M2_sft_adapter` | SFT 阶段 LoRA |
| 适配器 | `models/checkpoints/M3_dpo_adapter` | DPO 阶段 LoRA |
| 合库权重 | `models/merged/M1`~`M3` | 合并后权重，每个约 1.1 GB |
| 向量模型 | `models/base/bge-small-zh-v1.5` | 中文 embedding |

`models/` 与 `cache/` 已加入 `.gitignore`：前者是权重，后者是 pip / HuggingFace 缓存，合计约 7.2 GB，不属于源码。

## 研究阶段

按 `scripts/` 命名归纳（阶段脚本即实验记录，具体结论以 `results/` 中的 JSON 为准）：

| 阶段 | 主题 |
|---|---|
| P0 | GPU、推理与 LoRA 冒烟 |
| P1 | 数据集与库表审计 |
| P2 | 冒烟数据构建 |
| P3 | 基座模型基线评测 |
| P4–P6 | CPT / SFT / DPO 三段训练 |
| P7 | 流水线一致性验证 |
| P8 | 知识库、RAG、规则引擎、文档/图像/PCAP 证据流水线与助手 |
| P9 | 新材料回归（导出与校验） |
| P10 | PostgreSQL 迁移、向量入库与检索 |
| P11 | 结构化 / 文本规则 / 语义 / RAG / 融合 / 留出集评测 |
| P12 | 安全评审：复核队列、冲突分级、批量与工作流 |
| P13 | 回放与评测冻结 |

## 数据与证据说明

- `data/` 中的 `public_quarantine/` 存放由公开数据集（中文 SQuAD v2）转换而来的候选样本，仅用于数据审计，未进入训练。
- `evidence/` 中全部为合成材料：虚构的数据库配置截图、检查记录、抓包与办公文档，用于验证解析与证据定位链路。
- `knowledge_base/mipe_knowledge.db` 是 36 KB 的 SQLite 演示库，保留用于对照 Postgres 版本。

## 已知限制

1. 原型只覆盖「重要数据存储保密性」等少数测评项，规则库远未覆盖完整标准。
2. 判定结论依赖人工复核，模型输出不构成评估意见。
3. 部分脚本保留了原工作区的绝对路径（`/mnt/d/MIPE-PoC`），迁移后需调整。
4. `tests/` 与 `docs/` 在原工作区即为空目录，仓库中未保留。

## 许可

本仓库未附开源许可证，默认保留所有权利。如需引用或复用，请先联系作者。
