
import json
# import sqlite3
import tempfile

from pathlib import Path
# from contextlib import closing

import torch
import streamlit as st

# from src.knowledge_store import KnowledgeStore
# from src.knowledge_retriever import KnowledgeRetriever
from src.pg_connection import connect_postgres

from src.pg_knowledge_store import (
    PostgreSQLKnowledgeStore
)

from src.pg_knowledge_retriever import (
    PostgreSQLKnowledgeRetriever
)
from src.document_parser import DocumentParser
from src.review_batch import prepare_review_batch
from src.safe_review import QUEUES, CONFLICTS
from src.review_workflow import current_review, build_assessment, require_current_assessment
from src.rag_evidence_adapter import retrieve_packet, rag_extract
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

QUEUE_NAMES = {
    "ordinary_review": "普通审核",
    "priority_review": "重点复核（模型独有）",
    "evidence_conflicts": "规则候选冲突",
    "model_disagreements": "模型分歧"
}
ACTION_NAMES = {"PENDING": "待核查", "APPROVE": "确认", "REJECT": "拒绝", "RESOLVE": "解决分歧"}

# ==================================================
# 2. 模块加载
# ==================================================

@st.cache_resource

def load_knowledge():

    with connect_postgres() as conn:

        conn.execute("""
            SET TRANSACTION
            ISOLATION LEVEL REPEATABLE READ
            READ ONLY
        """)

        store = PostgreSQLKnowledgeStore(conn)

        units = store.load_all()

    if not units:
        raise ValueError(
            "PostgreSQL knowledge database is empty"
        )

    # 保留冻结知识清单作为PoC一致性基线，
    # 实际返回的知识来自PostgreSQL。

    manifest = json.loads(
        Path("knowledge_base/demo_units.json")
        .read_text(encoding="utf-8")
    )

    if units != manifest:
        raise ValueError(
            "PostgreSQL knowledge manifest mismatch"
        )

    return units



@st.cache_resource
def load_retriever():

    return PostgreSQLKnowledgeRetriever(
        connect_postgres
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

@st.cache_resource
def load_semantic_model():
    from src.semantic_evidence_extractor import SemanticEvidenceExtractor
    return SemanticEvidenceExtractor()


def semantic_adapter(mode):
    # Lazy initialization: errors are caught by prepare_review_batch per document.
    packet = None
    def extract(parsed):
        nonlocal packet
        if mode == "M3+RAG":
            if packet is None:
                packet = retrieve_packet(load_retriever())
            return rag_extract(parsed, load_semantic_model(), packet)
        return load_semantic_model().extract(parsed)
    return None if mode == "RULE" else extract


defaults = {
    "review_batch": None,
    "review_records": [],
    "review_events": [],
    "assessment_bundle": None,
    "extraction_mode": None,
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

# Existing sessions must never reuse approvals from the previous app.
if st.session_state.get("review_schema") != "P12-02B-v1":
    old_batch = st.session_state.get("batch_id", 0)
    for key, value in defaults.items():
        st.session_state[key] = value
    st.session_state.batch_id = old_batch + 1
    st.session_state.review_schema = "P12-02B-v1"

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


def invalidate_assessment():

    st.session_state.assessment_bundle = None

    st.session_state.assessment_result = None
    st.session_state.assessment_context = None
    st.session_state.model_draft = None


def reset_evidence():

    st.session_state.batch_id += 1

    for key in [
        "documents",
        "candidates",
        "verified_facts",
        "approvals",
        "review_records",
        "review_events"
    ]:
        st.session_state[key] = []

    st.session_state.raw_files = {}
    st.session_state.review_batch = None
    st.session_state.extraction_mode = None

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

        documents.append(document)

        raw_files[document_id] = {
            "filename": filename,
            "data": raw
        }

    return documents, raw_files


def review_args(decisions=None):
    return (PROJECT_ID, st.session_state.review_batch, st.session_state.raw_files,
            OBJECTS, st.session_state.batch_id,
            st.session_state.approvals if decisions is None else decisions)


def refresh_review():
    # Never use cached verified_facts as a source of truth.
    result = current_review(*review_args())
    st.session_state.verified_facts = result["verified_facts"]
    st.session_state.review_records = result["review_records"]
    return result


def check_assessment():
    knowledge, _ = load_rule()
    return require_current_assessment(*review_args(), knowledge, st.session_state.assessment_bundle)


def fail_closed(error):
    st.session_state.verified_facts = []
    st.session_state.review_records = []
    invalidate_assessment()
    st.error(f"当前审核或判定无效，请重新核查：{error}")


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
st.sidebar.write(
    "知识库：PostgreSQL 18.6"
)

st.sidebar.write(
    "向量检索：pgvector 0.8.1"
)

st.sidebar.write(
    "混合检索：BM25 + BGE + RRF"
)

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
            "技术": "PostgreSQL + JSONB + JSON Schema"
        },
        {
            "模块": "向量知识库",
            "技术": "pgvector + BGE 512维持久化"
        },
        {
            "模块": "混合检索",
            "技术": "BM25 + pgvector + RRF"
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
    mode = st.radio("本次抽取方式", ["RULE", "M3", "M3+RAG"],
                    format_func=lambda x: {"RULE": "仅规则（默认）", "M3": "规则 + M3", "M3+RAG": "规则 + M3 + RAG"}[x],
                    horizontal=True)
    files = st.file_uploader("选择模拟证据文件",
                             type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg", "pcap", "pcapng"],
                             accept_multiple_files=True, key=f"upload_{st.session_state.batch_id}")
    st.caption("点击解析将替换当前证据并使旧审批、判定及报告失效。模型抽取仅支持Word。切换抽取方式本身不会改变已加载批次。")
    if st.button("解析上传文件", type="primary"):
        if not files:
            st.warning("请先选择文件")
        else:
            reset_evidence()
            try:
                with st.spinner("正在解析和抽取证据..."):
                    docs, raw = parse_uploads(files)
                    batch = prepare_review_batch(PROJECT_ID, docs, raw, OBJECTS,
                                                 st.session_state.batch_id, semantic_adapter(mode))
                st.session_state.documents = docs
                st.session_state.raw_files = raw
                st.session_state.review_batch = batch
                st.session_state.extraction_mode = mode
                st.session_state.candidates = [c for entry in batch["documents"]
                    for key in ("rule_candidates", "model_candidates") for c in entry[key]]
                st.success(f"解析完成：{len(docs)}份文件，{len(st.session_state.candidates)}条原始候选")
            except Exception as error:
                reset_evidence()
                st.error(str(error))

    if st.session_state.review_batch is None:
        st.info("请先上传并解析证据")
        st.stop()
    try:
        review = refresh_review()
    except Exception as error:
        fail_closed(error)
        st.stop()
    view = review["review_view"]
    st.caption(f"当前批次：{st.session_state.batch_id} | 抽取方式：{st.session_state.extraction_mode} | 快照：{view['snapshot_id']}")
    cols = st.columns(3)
    cols[0].metric("证据文件", len(st.session_state.documents))
    cols[1].metric("原始候选", len(st.session_state.candidates))
    cols[2].metric("已审批事实", len(review["verified_facts"]))
    st.subheader("原始证据")
    st.dataframe([{"文件编号": d["document_id"], "文件名称": d["filename"],
                   "内容块": d["block_count"], "解析状态": d["parse_status"]} for d in st.session_state.documents])
    did = st.selectbox("查看证据解析详情", [d["document_id"] for d in st.session_state.documents],
                       key=f"doc_{st.session_state.batch_id}")
    with st.expander("解析内容及文件指纹"):
        st.json(next(d for d in st.session_state.documents if d["document_id"] == did))
    raw = st.session_state.raw_files[did]
    st.download_button("下载当前原始证据", raw["data"], file_name=raw["filename"], mime="application/octet-stream")
    with st.expander("抽取诊断及模型原始输出"):
        st.json(st.session_state.review_batch["diagnostics"])
    with st.expander("非E01观察（禁止审批为存储加密事实）"):
        st.json(view["excluded_observations"])
    st.subheader("分级人工审核")
    st.warning("格式校验通过不代表事实真实。请核对实际状态、时间、对象和保护范围；模型与规则分歧不得直接通过。")
    # One form per group: submitting it replaces only that group's decision.
    # All decisions are revalidated together against the current server snapshot.
    audit = {d["group_id"]: d for d in review["review_records"]}
    for q in QUEUES:
        groups = view["queues"][q]
        st.markdown(f"**{QUEUE_NAMES[q]}（{len(groups)}组）**")
        for g in groups:
            gid = g["group_id"]
            previous = audit[gid]
            with st.expander(f"{g['object_id']} | {g['field']} | {ACTION_NAMES[previous['decision']]}"):
                st.write("规则值：", g["rule_values"], "模型值：", g["model_values"])
                proposals = {p["candidate"]["candidate_id"]: p["candidate"] for p in g["proposals"]}
                labels = {}
                for p in g["proposals"]:
                    c = p["candidate"]; cid = c["candidate_id"]
                    labels.setdefault(cid, set()).add(p["method"])
                    st.write(f"{p['method']} | {c['value']} | {c['filename']} | {cid[:12]}")
                    for block in c["source_blocks"]:
                        st.caption(f"{block['location']} | {block['block_id']} | SHA256: {c['file_sha256']}")
                        st.text(block["content"])
                st.write("当前审核记录：", previous)
                allowed = ["PENDING", "REJECT", "RESOLVE" if q in CONFLICTS else "APPROVE"]
                with st.form(f"review_{gid}"):
                    action = st.selectbox("审核决定", allowed, format_func=lambda x: ACTION_NAMES[x])
                    chosen = st.selectbox("确认或解决分歧时选择具体证据（拒绝/待核查须不选择）",
                                          [""] + list(proposals),
                                          format_func=lambda x: "不选择" if not x else
                                          f"{'/'.join(sorted(labels[x]))} | {proposals[x]['value']} | {proposals[x]['filename']} | {x[:12]}")
                    reason = st.text_area("审核依据 / 拒绝原因 / 补证事项", max_chars=4000)
                    confirmed = st.checkbox("确认已核对原始证据、对象、时间及保护范围")
                    submitted = st.form_submit_button("保存本组审核决定")
                if submitted:
                    decision = {"project_id": PROJECT_ID, "snapshot_id": view["snapshot_id"],
                                "group_id": gid, "reviewer_id": "DEMO-REVIEWER", "decision": action,
                                "reason": reason, "confirmed": confirmed, "candidate_id": chosen or None}
                    proposed = [d for d in st.session_state.approvals if d["group_id"] != gid] + [decision]
                    try:
                        updated = current_review(*review_args(proposed))
                        from datetime import datetime, timezone
                        st.session_state.approvals = proposed
                        st.session_state.verified_facts = updated["verified_facts"]
                        st.session_state.review_records = updated["review_records"]
                        st.session_state.review_events.append({"time_utc": datetime.now(timezone.utc).isoformat(),
                                                               "decision": decision})
                        invalidate_assessment()
                        st.rerun()
                    except Exception as error:
                        st.error(str(error))
    with st.expander("当前已审批事实及审核记录"):
        st.json(review["verified_facts"])
        st.json(review["review_records"])
    audit_export = {"project_id": PROJECT_ID, "snapshot_id": view["snapshot_id"],
                    "batch_id": st.session_state.batch_id, "extraction_mode": st.session_state.extraction_mode,
                    "review_view": view, "decisions": st.session_state.approvals,
                    "review_records": review["review_records"], "review_events": st.session_state.review_events,
                    "verified_facts": review["verified_facts"], "diagnostics": st.session_state.review_batch["diagnostics"],
                    "production_enabled": False}
    st.download_button("下载当前批次审核及错误记录", json.dumps(audit_export, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name="MIPE_review_audit.json", mime="application/json")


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

            knowledge, _ = load_rule()
            assessment = build_assessment(*review_args(), knowledge, scoped_objects, inventory_complete)
            st.session_state.assessment_bundle = assessment
            st.session_state.assessment_result = assessment["result"]
            st.session_state.assessment_context = assessment["context"]

            st.success("确定性规则判定完成")

        except Exception as error:

            st.error(str(error))

    result = None
    if st.session_state.assessment_bundle is not None:
        try:
            current = check_assessment()
            result = current["result"]
            st.session_state.assessment_result = result
            st.session_state.assessment_context = current["context"]
        except Exception as error:
            fail_closed(error)
            st.stop()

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

    if st.session_state.assessment_bundle is None:
        st.info("请先完成缺陷辅助判定")
        st.stop()
    try:
        current = check_assessment()
        context = current["context"]
        st.session_state.assessment_result = current["result"]
        report = render_report(context)
    except Exception as error:
        fail_closed(error)
        st.stop()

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
