
import json
import sqlite3
import tempfile

from pathlib import Path
from contextlib import closing

import torch
import streamlit as st

from src.knowledge_store import KnowledgeStore
from src.knowledge_retriever import KnowledgeRetriever
from src.document_parser import DocumentParser
from src.evidence_pipeline import EvidencePipeline
from src.rule_engine import RuleEngine

from src.assessment_assistant import (
    AssessmentAssistant,
    build_context,
    validate_output,
    render_report,
    OutputValidationError
)

# ==================================================
# 1. 系统配置
# ==================================================

st.set_page_config(
    page_title="MIPE 商用密码辅助评估",
    page_icon="🔐",
    layout="wide"
)

PROJECT_ID = "PROJECT-DEMO-001"

OBJECTS = [
    "DB-01",
    "DB-02",
    "DB-03",
    "DB-04"
]

STATUS_NAMES = {
    "PASS": "符合",
    "FAIL": "不符合",
    "PARTIAL": "部分符合",
    "UNKNOWN": "证据不足",
    "NA": "不适用",
    "REVIEW": "待人工核查"
}

FIELD_NAMES = {
    "encryption_enabled": "存储加密状态",
    "algorithm_name": "密码算法名称",
    "planned_algorithm": "计划采用算法",
    "protocol_observation": "协议观察"
}

SEMANTIC_NAMES = {
    "CONFIG_DECLARATION": "配置声明",
    "INSPECTION_DECLARATION": "检测声明",
    "DESIGN_REQUIREMENT": "设计要求",
    "SCREENSHOT_DECLARATION": "截图声明",
    "NETWORK_OBSERVATION": "网络协议观察"
}

pipeline = EvidencePipeline(PROJECT_ID)

# ==================================================
# 2. 模块加载
# ==================================================

@st.cache_resource
def load_knowledge():

    manifest = json.loads(
        Path("knowledge_base/demo_units.json")
        .read_text(encoding="utf-8")
    )

    with closing(
        sqlite3.connect(
            "knowledge_base/mipe_knowledge.db"
        )
    ) as conn:

        store = KnowledgeStore(conn)

        units = [
            store.get(
                item["knowledge_id"],
                item["version"]
            )
            for item in manifest
        ]

    if units != manifest:
        raise ValueError("Knowledge manifest mismatch")

    return units


@st.cache_resource
def load_retriever():

    return KnowledgeRetriever(
        load_knowledge()
    )


@st.cache_resource
def load_assistant():

    return AssessmentAssistant()


@st.cache_resource
def load_image_parser():

    from src.image_parser import ImageParser

    return ImageParser()


@st.cache_resource
def load_pcap_parser():

    from src.pcap_parser import PcapParser

    return PcapParser()


def load_rule():

    knowledge = next(
        item for item in load_knowledge()
        if item["knowledge_id"] == "MIPE-DEMO-001"
        and item["version"] == "0.1.0"
    )

    return knowledge, RuleEngine(knowledge)


# ==================================================
# 3. 会话状态
# ==================================================

defaults = {
    "documents": [],
    "raw_files": {},
    "candidates": [],
    "verified_facts": [],
    "approvals": [],
    "batch_id": 0,
    "assessment_result": None,
    "assessment_context": None,
    "model_draft": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


def invalidate_assessment():

    st.session_state.assessment_result = None
    st.session_state.assessment_context = None
    st.session_state.model_draft = None


def reset_evidence():

    st.session_state.batch_id += 1

    for key in [
        "documents",
        "candidates",
        "verified_facts",
        "approvals"
    ]:
        st.session_state[key] = []

    st.session_state.raw_files = {}

    invalidate_assessment()


# ==================================================
# 4. 实际上传文件处理
# ==================================================

def parse_uploads(files):

    if not files:
        raise ValueError("请选择证据文件")

    if len(files) > 10:
        raise ValueError("本次最多上传10份文件")

    if sum(f.size for f in files) > 40 * 1024**2:
        raise ValueError("文件总大小不得超过40 MiB")

    documents = []
    candidates = []
    raw_files = {}

    for i, uploaded in enumerate(files, 1):

        filename = Path(uploaded.name).name

        if filename != uploaded.name:
            raise ValueError("非法文件名")

        suffix = Path(filename).suffix.lower()

        raw = uploaded.getvalue()

        document_id = f"UPLOAD-{i:03d}"

        with tempfile.TemporaryDirectory() as temp:

            path = Path(temp) / filename
            path.write_bytes(raw)

            if suffix in [".pdf", ".docx", ".xlsx"]:

                parser = DocumentParser()

            elif suffix in [".png", ".jpg", ".jpeg"]:

                parser = load_image_parser()

            elif suffix in [".pcap", ".pcapng"]:

                parser = load_pcap_parser()

            else:
                raise ValueError("不支持的文件格式")

            document = parser.parse(
                path,
                PROJECT_ID,
                document_id
            )

            extracted = pipeline.extract(
                document,
                temp
            )

        documents.append(document)
        candidates.extend(extracted)

        raw_files[document_id] = {
            "filename": filename,
            "data": raw
        }

    return documents, candidates, raw_files


# ==================================================
# 5. 知识问答
# ==================================================

@torch.inference_mode()
def generate_knowledge_answer(question, hits):

    assistant = load_assistant()

    packet = [
        {
            "knowledge_id": hit["knowledge_id"],
            "version": hit["version"],
            "assessment_item":
                hit["knowledge"]["assessment_item"],
            "normative_basis":
                hit["knowledge"]["normative_basis"],
            "evidence_types":
                hit["knowledge"]["evidence_types"],
            "remediation":
                hit["knowledge"]["remediation"]
        }
        for hit in hits
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "你是密码技术专业知识问答助手。"
                "以下知识仅为模拟材料，"
                "不能作为正式标准依据。"
                "仅根据提供的知识回答，"
                "材料不足时说明无法确认。"
                "不得虚构标准条款或风险等级。"
            )
        },
        {
            "role": "user",
            "content": (
                "问题：" + question
                + "\n候选知识：\n"
                + json.dumps(
                    packet,
                    ensure_ascii=False
                )
            )
        }
    ]

    text = assistant.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = assistant.tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to("cuda")

    n = inputs["input_ids"].shape[1]

    if n > 2048:
        raise ValueError("知识上下文超过限制")

    output = assistant.model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None
    )

    return assistant.tokenizer.decode(
        output[0][n:],
        skip_special_tokens=True
    ).strip()


# ==================================================
# 6. 侧边栏
# ==================================================

st.sidebar.title("MIPE")

st.sidebar.caption(
    "商用密码应用安全性辅助评估"
)

st.sidebar.info(
    "模拟项目 · 本地单用户PoC"
)

page = st.sidebar.radio(
    "业务功能",
    [
        "项目概览",
        "密评知识问答",
        "证据辅助核查",
        "缺陷辅助判定",
        "报告辅助生成"
    ]
)

st.sidebar.divider()

st.sidebar.write("项目编号")

st.sidebar.code(
    PROJECT_ID,
    language=None
)

st.sidebar.write("模型：Qwen3-0.6B M3")
st.sidebar.write("检索：BM25 + BGE + RRF")

if st.sidebar.button("清空当前证据"):

    reset_evidence()
    st.rerun()

st.title("商用密码应用安全性辅助评估系统")

st.warning(
    "本系统仅用于模拟工程验证。"
    "知识、规则及审核记录不构成正式密评依据。"
    "请勿上传未经授权的实际项目材料。"
)

# ==================================================
# 7. 项目概览
# ==================================================

if page == "项目概览":

    st.subheader("项目概览")

    cols = st.columns(4)

    cols[0].metric(
        "知识单元",
        len(load_knowledge())
    )

    cols[1].metric(
        "证据文件",
        len(st.session_state.documents)
    )

    cols[2].metric(
        "候选事实",
        len(st.session_state.candidates)
    )

    cols[3].metric(
        "模拟审批事实",
        len(st.session_state.verified_facts)
    )

    st.subheader("系统模块")

    st.table([
        {
            "模块": "六要素知识库",
            "技术": "SQLite + JSON Schema"
        },
        {
            "模块": "混合检索",
            "技术": "BM25 + BGE + RRF"
        },
        {
            "模块": "模型训练",
            "技术": "CPT + SFT + DPO"
        },
        {
            "模块": "文档解析",
            "技术": "PDF / Word / Excel"
        },
        {
            "模块": "截图解析",
            "技术": "RapidOCR"
        },
        {
            "模块": "网络证据",
            "技术": "TShark"
        },
        {
            "模块": "规则判定",
            "技术": "确定性规则引擎"
        }
    ])

    st.subheader("当前知识库")

    st.dataframe([
        {
            "知识编号": item["knowledge_id"],
            "版本": item["version"],
            "测评层面":
                item["assessment_item"]["domain"],
            "测评项":
                item["assessment_item"]["name"]
        }
        for item in load_knowledge()
    ])


# ==================================================
# 8. 密评知识问答
# ==================================================

elif page == "密评知识问答":

    st.subheader("密评知识问答")

    question = st.text_area(
        "请输入问题",
        value="如何核查数据库的重要数据存储保密性？",
        max_chars=1000
    )

    use_model = st.checkbox(
        "调用M3生成问答草稿",
        value=True
    )

    if st.button("检索并回答", type="primary"):

        if not question.strip():

            st.warning("请输入问题")

        else:

            try:

                with st.spinner("正在检索知识库..."):

                    hits = load_retriever().search(
                        question,
                        top_k=3
                    )

                st.subheader("候选知识")

                for hit in hits:

                    item = hit["knowledge"]

                    with st.expander(
                        item["knowledge_id"]
                        + " | "
                        + item["assessment_item"]["name"]
                    ):

                        st.write(
                            "RRF分数：",
                            hit["rrf_score"]
                        )

                        st.json(item)

                st.info(
                    "当前检索未设置正式相关性阈值，"
                    "候选知识不等于适用的判定依据。"
                )

                if use_model and hits:

                    with st.spinner("M3正在生成回答..."):

                        answer = generate_knowledge_answer(
                            question,
                            hits
                        )

                    st.subheader("M3问答草稿")

                    st.warning("模型语义正确性尚未审核")

                    st.text(answer)

            except Exception as error:

                st.error(str(error))


# ==================================================
# 9. 证据辅助核查
# ==================================================

elif page == "证据辅助核查":

    st.subheader("上传测评证据")

    files = st.file_uploader(
        "选择模拟证据文件",
        type=[
            "pdf", "docx", "xlsx",
            "png", "jpg", "jpeg",
            "pcap", "pcapng"
        ],
        accept_multiple_files=True,
        key=f"upload_{st.session_state.batch_id}"
    )

    st.caption(
        "点击解析后，新文件批次将替换当前证据，"
        "旧审批和判定结果将失效。"
    )

    if st.button("解析上传文件", type="primary"):

        if not files:

            st.warning("请先选择文件")

        else:

            reset_evidence()

            try:

                with st.spinner("正在解析证据..."):

                    docs, candidates, raw = parse_uploads(
                        files
                    )

                st.session_state.documents = docs
                st.session_state.candidates = candidates
                st.session_state.raw_files = raw

                st.success(
                    f"解析完成：{len(docs)}份文件，"
                    f"{len(candidates)}条候选事实"
                )

            except Exception as error:

                st.error(str(error))

    documents = st.session_state.documents
    candidates = st.session_state.candidates

    cols = st.columns(3)

    cols[0].metric("证据文件", len(documents))
    cols[1].metric("候选事实", len(candidates))

    cols[2].metric(
        "已审批事实",
        len(st.session_state.verified_facts)
    )

    if documents:

        st.subheader("已加载证据文件")

        st.dataframe([
            {
                "文件编号": item["document_id"],
                "文件名称": item["filename"],
                "内容块": item["block_count"],
                "解析状态": item["parse_status"]
            }
            for item in documents
        ])

        selected_doc = st.selectbox(
            "查看证据解析详情",
            options=[
                item["document_id"]
                for item in documents
            ],
            key=f"doc_{st.session_state.batch_id}"
        )

        document = next(
            item for item in documents
            if item["document_id"] == selected_doc
        )

        with st.expander("解析内容及文件指纹"):

            st.json(document)

        raw = st.session_state.raw_files[
            selected_doc
        ]

        st.download_button(
            "下载当前原始证据",
            data=raw["data"],
            file_name=raw["filename"],
            mime="application/octet-stream"
        )

    if candidates:

        st.subheader("候选事实")

        st.dataframe([
            {
                "对象": item["object_id"],
                "字段": FIELD_NAMES.get(
                    item["field"],
                    item["field"]
                ),
                "内容": str(item["value"]),
                "语义": SEMANTIC_NAMES.get(
                    item["semantic_type"],
                    item["semantic_type"]
                ),
                "文件": item["filename"],
                "来源位置": "；".join(
                    block["location"]
                    for block in item["source_blocks"]
                )
            }
            for item in candidates
        ])

        eligible = {
            item["candidate_id"]: item
            for item in candidates
            if item["field"] == "encryption_enabled"
            and item["object_id"] in OBJECTS
            and item["semantic_type"] in [
                "CONFIG_DECLARATION",
                "INSPECTION_DECLARATION",
                "SCREENSHOT_DECLARATION"
            ]
            and type(item["value"]) is bool
        }

        st.subheader("模拟证据审核")

        st.caption(
            "当前只允许确认存储加密状态。"
            "算法名称、设计方案及网络协议观察"
            "不得直接作为合规事实。"
        )

        def candidate_label(cid):

            item = eligible[cid]

            return (
                f"{item['object_id']} | "
                f"{item['value']} | "
                f"{item['filename']} | "
                f"{cid[:8]}"
            )

        with st.form(
            f"review_{st.session_state.batch_id}"
        ):

            approved_ids = st.multiselect(
                "选择已人工核查的候选事实",
                options=list(eligible),
                format_func=candidate_label,
                default=[
                    item["candidate_id"]
                    for item in
                    st.session_state.approvals
                    if item["candidate_id"] in eligible
                ]
            )

            confirm = st.checkbox(
                "确认已检查所选模拟证据的"
                "内容、归属及来源位置"
            )

            submitted = st.form_submit_button(
                "提交模拟审批"
            )

        if submitted:

            if not confirm:

                st.warning("需要确认核查操作")

            else:

                try:

                    approvals = [
                        {
                            "candidate_id": cid,
                            "project_id": PROJECT_ID,
                            "reviewer_id": "DEMO-REVIEWER",
                            "decision": "APPROVE",
                            "review_mode": "synthetic_demo"
                        }
                        for cid in approved_ids
                    ]

                    verified = pipeline.materialize_verified(
                        candidates,
                        approvals
                    )

                    st.session_state.approvals = approvals

                    st.session_state.verified_facts = verified

                    invalidate_assessment()

                    st.success(
                        f"已保存{len(verified)}条模拟审批事实"
                    )

                except Exception as error:

                    st.error(str(error))

        with st.expander("当前已审批事实"):

            st.json(
                st.session_state.verified_facts
            )


# ==================================================
# 10. 缺陷辅助判定
# ==================================================

elif page == "缺陷辅助判定":

    st.subheader("数据库存储保密性辅助判定")

    if not st.session_state.documents:

        st.info("请先上传并解析模拟证据")

        st.stop()

    st.write(
        "当前仅支持 MIPE-DEMO-001 / 0.1.0"
    )

    with st.form(
        f"assessment_{st.session_state.batch_id}"
    ):

        scoped_objects = st.multiselect(
            "已核查为适用的数据库对象",
            options=OBJECTS
        )

        inventory_complete = st.checkbox(
            "确认四个模拟数据库对象的清单完整"
        )

        run_assessment = st.form_submit_button(
            "执行确定性规则判定"
        )

    if run_assessment:

        invalidate_assessment()

        try:

            knowledge, engine = load_rule()

            # 未选择的对象保持适用性未知，
            # 不自动视为不适用。
            scope = [
                {
                    "evidence_id": f"UI-SCOPE-{obj}",
                    "project_id": PROJECT_ID,
                    "object_id": obj,
                    "evidence_type": "SCOPE",
                    "field": "requires_confidentiality",
                    "value": True,
                    "verified": True,
                    "review_mode": "synthetic_demo",
                    "source_ref":
                        f"synthetic_ui_scope_review/{obj}"
                }
                for obj in scoped_objects
            ]

            evidence = (
                scope
                + st.session_state.verified_facts
            )

            result = engine.evaluate(
                PROJECT_ID,
                OBJECTS,
                evidence,
                inventory_complete=inventory_complete
            )

            context = build_context(
                "请分析数据库存储保密性核查结果。",
                knowledge,
                result,
                evidence
            )

            st.session_state.assessment_result = result

            st.session_state.assessment_context = context

            st.success("确定性规则判定完成")

        except Exception as error:

            st.error(str(error))

    result = st.session_state.assessment_result

    if result is not None:

        cols = st.columns(3)

        cols[0].metric(
            "辅助判定结果",
            STATUS_NAMES[result["status"]]
        )

        cols[1].metric(
            "已确认问题",
            len(result["confirmed_defects"])
        )

        cols[2].metric(
            "待核查对象",
            len(result["pending_objects"])
        )

        st.subheader("对象级判定")

        st.dataframe([
            {
                "对象": item["object_id"],
                "结果": STATUS_NAMES[item["status"]],
                "缺陷数":
                    len(item["confirmed_defects"]),
                "是否待核查":
                    item["review_required"]
            }
            for item in result["objects"]
        ])

        st.subheader("已确认问题")

        st.json(
            result["confirmed_defects"]
        )

        st.subheader("待核查事项")

        st.json(
            st.session_state
            .assessment_context["pending"]
        )

        with st.expander("完整规则执行记录"):

            st.json(result)

        if st.button("调用M3生成辅助分析"):

            try:

                with st.spinner("M3推理中..."):

                    inference = load_assistant().generate(
                        st.session_state.assessment_context
                    )

                try:

                    validated = validate_output(
                        inference["response"],
                        st.session_state.assessment_context
                    )

                    draft = {
                        "contract": "PASS",
                        "semantic_review": "PENDING",
                        "inference": inference,
                        "output": validated
                    }

                except OutputValidationError as error:

                    draft = {
                        "contract": "REVIEW_REQUIRED",
                        "semantic_review": "UNVERIFIED",
                        "inference": inference,
                        "validation_error": str(error)
                    }

                st.session_state.model_draft = draft

            except Exception as error:

                st.session_state.model_draft = None
                st.error(str(error))

        draft = st.session_state.model_draft

        if draft:

            st.subheader("M3辅助分析结果")

            if draft["contract"] == "PASS":

                st.success(
                    "结构化输出通过，语义仍需审核"
                )

            else:

                st.warning(
                    "模型输出契约未通过，"
                    "不影响规则判定结果"
                )

                st.write(
                    draft["validation_error"]
                )

            with st.expander("查看模型原始输出"):

                st.text(
                    draft["inference"]["response"]
                )


# ==================================================
# 11. 报告辅助生成
# ==================================================

elif page == "报告辅助生成":

    st.subheader("辅助评估报告")

    context = st.session_state.assessment_context

    if context is None:

        st.info("请先完成缺陷辅助判定")

        st.stop()

    report = render_report(context)

    st.markdown(
        report,
        unsafe_allow_html=False
    )

    st.download_button(
        label="下载辅助评估报告",
        data=report.encode("utf-8"),
        file_name="MIPE_demo_assessment.md",
        mime="text/markdown"
    )

    st.download_button(
        label="下载结构化判定结果",
        data=json.dumps(
            st.session_state.assessment_result,
            ensure_ascii=False,
            indent=2
        ).encode("utf-8"),
        file_name="MIPE_demo_assessment.json",
        mime="application/json"
    )

    draft = st.session_state.model_draft

    if draft:

        st.subheader("独立模型草稿")

        st.warning(
            "模型草稿未纳入确定性报告，"
            "需要另行审核"
        )

        st.download_button(
            label="下载模型原始推理及校验记录",
            data=json.dumps(
                draft,
                ensure_ascii=False,
                indent=2
            ).encode("utf-8"),
            file_name="MIPE_model_draft.json",
            mime="application/json"
        )
