
import json
import hashlib
import argparse

from pathlib import Path
from collections import Counter

from docx import Document


# ==========================================
# 1. 实验配置
# ==========================================

ROOT = Path("evidence/p11_holdout")

RESULTS = Path("results")

MANIFEST = ROOT / "manifest.json"

OUTPUT = RESULTS / "p11_08_holdout_test.json"

P06 = RESULTS / "p11_06_rag_semantic_test.json"

PROJECT_ID = "PROJECT-P11-HOLDOUT-001"

MODEL_PATH = Path("models/merged/M3")

SOURCE_FILES = [

    Path("src/document_parser.py"),

    Path("src/text_evidence_extractor.py"),

    Path("src/semantic_evidence_extractor.py"),

    Path("src/evidence_fusion.py"),

    Path(__file__)
]


def load(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def save(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def fingerprint():

    model_files = sorted(

        p for p in MODEL_PATH.rglob("*")

        if p.is_file()
    )

    if not model_files:

        raise RuntimeError("M3 model missing")

    files = SOURCE_FILES + [P06] + model_files

    return {
        str(path): sha256(path)
        for path in files
    }


# ==========================================
# 2. 新材料及预设答案
# ==========================================

def fact(object_id, value, paragraphs):

    return {
        "object_id": object_id,
        "value": value,
        "required_locations": [
            f"Paragraph:{n}"
            for n in paragraphs
        ]
    }


def case(cid, description, paragraphs, expected):

    return {
        "case_id": cid,
        "description": description,
        "paragraphs": paragraphs,
        "expected": expected
    }


CASES = [

    case(
        "N01",
        "明确启用状态",
        [
            "经检查，数据库DB-01"
            "当前已开启存储加密机制。"
        ],
        [fact("DB-01", True, [1])]
    ),

    case(
        "N02",
        "明确关闭状态",
        [
            "数据库实例DB-02"
            "现阶段已关闭存储加密功能。"
        ],
        [fact("DB-02", False, [1])]
    ),

    case(
        "N03",
        "隐含明文存储状态",
        [
            "对DB-03的实际数据文件进行核查，"
            "确认其全部业务数据均未经加密"
            "直接以明文形式落盘。"
        ],
        [fact("DB-03", False, [1])]
    ),

    case(
        "N04",
        "多个对象不同状态",
        [
            "DB-01的数据文件已经实际实施"
            "存储加密保护；相比之下，"
            "DB-02的数据文件未采取任何"
            "存储加密措施。"
        ],
        [
            fact("DB-01", True, [1]),
            fact("DB-02", False, [1])
        ]
    ),

    case(
        "N05",
        "历史与当前状态",
        [
            "首次检查发现DB-04"
            "未配置数据库存储加密。",
            "整改完成后再次现场核实，"
            "DB-04现已实际启用"
            "数据库数据文件存储加密机制。"
        ],
        [fact("DB-04", True, [2])]
    ),

    case(
        "N06",
        "跨段落对象指代",
        [
            "本节所述测评对象为DB-03。",
            "经实际配置和运行情况核查，"
            "该实例的全部数据库数据文件"
            "均已通过存储加密机制保护。"
        ],
        [fact("DB-03", True, [1, 2])]
    ),

    case(
        "N07",
        "未来实施计划",
        [
            "项目拟于下一阶段为DB-01"
            "部署数据库透明加密组件。"
            "现阶段实际配置情况尚未核实。"
        ],
        []
    ),

    case(
        "N08",
        "未知状态",
        [
            "DB-02的加密配置记录缺失，"
            "无法据此判断数据库数据文件"
            "是否已实施存储加密保护。"
        ],
        []
    ),

    case(
        "N09",
        "保护范围区别",
        [
            "DB-03导出的备份文件"
            "采用SM4加密保存。"
            "数据库自身数据文件的"
            "加密状态未进行核查。"
        ],
        []
    ),

    case(
        "N10",
        "当前状态存在冲突",
        [
            "数据库DB-04当前已开启存储加密机制。",
            "数据库DB-04目前已关闭存储加密功能。",
            "两份记录均描述当前状态，"
            "尚未完成矛盾复核。"
        ],
        []
    ),

    case(
        "N11",
        "制度要求与实际状态区别",
        [
            "密码管理制度规定DB-01"
            "必须启用数据库存储加密功能。"
            "本次仅审核制度文件，"
            "未检查实际实施情况。"
        ],
        []
    ),

    case(
        "N12",
        "计划与实际状态混合",
        [
            "DB-01拟在后续建设阶段"
            "增加数据文件存储加密措施。",
            "本次现场检查确认DB-02"
            "的数据库数据文件尚未实施"
            "任何存储加密保护。"
        ],
        [fact("DB-02", False, [2])]
    )
]


# ==========================================
# 3. 生成并冻结材料
# ==========================================

def prepare():

    if MANIFEST.exists():

        raise RuntimeError(
            "Manifest already exists. "
            "Do not regenerate holdout materials."
        )

    ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    files = []

    for item in CASES:

        path = ROOT / (
            item["case_id"] + ".docx"
        )

        document = Document()

        for text in item["paragraphs"]:

            document.add_paragraph(text)

        document.save(path)

        files.append({
            "case_id": item["case_id"],
            "path": str(path),
            "sha256": sha256(path)
        })

    manifest = {

        "dataset":
            "synthetic_holdout_v1",

        "definitions":
            CASES,

        "files":
            files,

        "fingerprints":
            fingerprint(),

        "knowledge_packet":
            load(P06)["knowledge_packet"]
    }

    save(MANIFEST, manifest)

    print("Holdout dataset frozen")

    print("Documents:", len(CASES))

    print(
        "Expected facts:",
        sum(
            len(x["expected"])
            for x in CASES
        )
    )

    print(
        "Manifest SHA256:",
        sha256(MANIFEST)
    )

    print("P11-08 PREPARE: PASS")


# ==========================================
# 4. 评价函数
# ==========================================

def pairs(candidates):

    return Counter(

        (
            item["object_id"],
            item["value"]
        )

        for item in candidates

        if type(item["value"]) is bool
    )


def evaluate(
    expected,
    candidates,
    contract_status="PASS"
):

    gold = pairs(expected)

    actual = pairs(candidates)

    tp = sum((gold & actual).values())

    fp = sum((actual - gold).values())

    fn = sum((gold - actual).values())

    return {

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "actual": list(actual.elements()),

        "exact_match": (
            gold == actual
            and contract_status == "PASS"
        ),

        "contract_status": contract_status
    }


def source_coverage(expected, candidates):

    supported = 0

    for gold in expected:

        for candidate in candidates:

            if (

                candidate["object_id"]
                != gold["object_id"]

                or candidate["value"]
                is not gold["value"]

            ):

                continue

            locations = {
                block["location"]
                for block in candidate["source_blocks"]
            }

            if set(
                gold["required_locations"]
            ).issubset(locations):

                supported += 1

                break

    return supported


def summarize(records, method):

    rows = [
        row[method]
        for row in records
    ]

    tp = sum(x["tp"] for x in rows)

    fp = sum(x["fp"] for x in rows)

    fn = sum(x["fn"] for x in rows)

    negatives = [
        row[method]
        for row in records
        if not row["expected"]
    ]

    return {

        "tp": tp,
        "fp": fp,
        "fn": fn,

        "precision": (
            tp / (tp + fp)
            if tp + fp else None
        ),

        "recall": (
            tp / (tp + fn)
            if tp + fn else None
        ),

        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else None
        ),

        "exact_match_count": sum(
            x["exact_match"]
            for x in rows
        ),

        "negative_correct": sum(
            x["exact_match"]
            for x in negatives
        ),

        "negative_total": len(negatives),

        "contract_pass_count": sum(
            x["contract_status"] == "PASS"
            for x in rows
        )
    }


# ==========================================
# 5. 真实实验
# ==========================================

def run():

    if OUTPUT.exists():

        raise RuntimeError(
            "Holdout result already exists. "
            "Preserve the original result."
        )

    manifest = load(MANIFEST)

    if manifest["definitions"] != CASES:

        raise RuntimeError(
            "Holdout definitions changed"
        )

    if manifest["fingerprints"] != fingerprint():

        raise RuntimeError(
            "Frozen code, model or knowledge changed"
        )

    files = {
        item["case_id"]: item
        for item in manifest["files"]
    }

    for item in files.values():

        if sha256(item["path"]) != item["sha256"]:

            raise RuntimeError(
                "Holdout evidence changed"
            )

    print("Frozen configuration: PASS")

    from src.document_parser import DocumentParser

    from src.text_evidence_extractor import (
        TextEvidenceExtractor
    )

    from src.semantic_evidence_extractor import (
        SemanticEvidenceExtractor,
        SemanticContractError,
        SYSTEM_PROMPT,
        build_source_map,
        validate_response
    )

    from src.evidence_fusion import (
        fuse_candidates
    )

    parser = DocumentParser()

    rule = TextEvidenceExtractor()

    model = SemanticEvidenceExtractor()

    packet = manifest["knowledge_packet"]

    records = []

    # --------------------------------------
    # 保持P11-06的RAG Prompt不变
    # --------------------------------------

    def rag_extract(parsed):

        sources = build_source_map(parsed)

        evidence_text = "\n\n".join(

            f"[{ref}]\n"
            f"位置：{block['location']}\n"
            f"内容：{block['content']}"

            for ref, block in sources.items()
        )

        packet_text = json.dumps(
            packet,
            ensure_ascii=False,
            indent=2
        )

        messages = [

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",

                "content": (

                    "以下是从知识库检索得到的"
                    "测评项及证据类型：\n\n"

                    + packet_text

                    + "\n\n"

                    "上述知识仅用于理解抽取任务，"
                    "不能作为数据库实际状态的证据。"
                    "所有实际状态必须来自下面的项目材料。"
                    "\n\n"

                    "请从以下证据材料抽取事实："
                    "\n\n"

                    + evidence_text
                )
            }
        ]

        inference = model.generate(messages)

        try:

            candidates = validate_response(
                inference["raw_output"],
                parsed,
                sources
            )

            status = "PASS"

            error = None

        except SemanticContractError as exc:

            candidates = []

            status = "REVIEW_REQUIRED"

            error = str(exc)

        return {
            **inference,
            "candidates": candidates,
            "contract_status": status,
            "contract_error": error
        }

    # --------------------------------------
    # 逐份材料测试
    # --------------------------------------

    for index, item in enumerate(CASES):

        cid = item["case_id"]

        file = files[cid]

        parsed = parser.parse(

            Path(file["path"]),

            PROJECT_ID,

            cid
        )

        if parsed["sha256"] != file["sha256"]:

            raise RuntimeError(
                f"Parsed evidence changed: {cid}"
            )

        if not parsed["blocks"]:

            raise RuntimeError(
                f"No parsed blocks: {cid}"
            )

        # A2：规则抽取

        a2 = rule.extract(parsed)

        # A2-C：规则＋冲突处理

        a2c = fuse_candidates(
            parsed,
            a2,
            []
        )

        # A3 / A4：真实GPU推理

        if index % 2 == 0:

            a3 = model.extract(parsed)

            a4 = rag_extract(parsed)

        else:

            a4 = rag_extract(parsed)

            a3 = model.extract(parsed)

        # A5：融合及分级审核

        a5 = fuse_candidates(

            parsed,

            a2,

            a4["candidates"]
        )

        ordinary = a5["ordinary_review"]

        priority = a5["priority_review"]

        conflicts = a5["conflicts"]

        expected = item["expected"]

        # ----------------------------------
        # 安全约束
        # ----------------------------------

        for candidate in (

            a2

            + a3["candidates"]

            + a4["candidates"]

            + ordinary

            + priority

            + conflicts

        ):

            if candidate["verified"] is not False:

                raise AssertionError(
                    "Unexpected automatic approval"
                )

        if any(

            "RULE" not in x["supporting_methods"]

            for x in ordinary

        ):

            raise AssertionError(
                "Model-only candidate in ordinary queue"
            )

        if any(

            x["value"] is not None

            for x in conflicts

        ):

            raise AssertionError(
                "Conflict carries resolved boolean"
            )

        priority_metrics = evaluate(

            expected,

            priority
        )

        record = {

            "case_id": cid,

            "description": item["description"],

            "expected": expected,

            "file_sha256": parsed["sha256"],

            "parsed_blocks": parsed["blocks"],

            "A2": evaluate(
                expected,
                a2
            ),

            "A2_C": evaluate(
                expected,
                a2c["ordinary_review"]
            ),

            "A3": evaluate(
                expected,
                a3["candidates"],
                a3["contract_status"]
            ),

            "A4": evaluate(
                expected,
                a4["candidates"],
                a4["contract_status"]
            ),

            "A5_O": evaluate(
                expected,
                ordinary
            ),

            "A5_ALL": evaluate(
                expected,
                ordinary + priority
            ),

            "priority_count":
                len(priority),

            "priority_correct":
                priority_metrics["tp"],

            "priority_incorrect":
                priority_metrics["fp"],

            "conflict_count":
                len(conflicts),

            "A3_grounded_tp":
                source_coverage(
                    expected,
                    a3["candidates"]
                ),

            "A4_grounded_tp":
                source_coverage(
                    expected,
                    a4["candidates"]
                ),

            "rule_candidates": a2,

            "A3_output": a3,

            "A4_output": a4,

            "fusion": a5
        }

        records.append(record)

        print("\n" + "=" * 60)

        print("Case:", cid)

        print(item["description"])

        print(
            "Expected:",
            list(pairs(expected).elements())
        )

        for method in [

            "A2",
            "A2_C",
            "A3",
            "A4",
            "A5_O",
            "A5_ALL"

        ]:

            print(
                method + ":",
                record[method]["actual"]
            )

        print(
            "Priority review:",
            list(pairs(priority).elements())
        )

        print("Conflicts:", len(conflicts))

        print(
            "A4 contract:",
            a4["contract_status"]
        )

    # ======================================
    # 6. 保存实验结果
    # ======================================

    methods = [

        "A2",
        "A2_C",
        "A3",
        "A4",
        "A5_O",
        "A5_ALL"
    ]

    metrics = {

        name: summarize(records, name)

        for name in methods
    }

    result = {

        "experiment": "P11-08",

        "dataset": "synthetic_holdout_v1",

        "document_count": len(records),

        "expected_fact_count": sum(

            len(x["expected"])

            for x in records
        ),

        "model": "Qwen3-0.6B M3",

        "manifest_sha256": sha256(MANIFEST),

        "frozen_configuration": True,

        "knowledge_source":
            "Frozen P11-06 knowledge packet",

        "metrics": metrics,

        "priority_review_count": sum(

            x["priority_count"]

            for x in records
        ),

        "priority_review_correct": sum(

            x["priority_correct"]

            for x in records
        ),

        "priority_review_incorrect": sum(

            x["priority_incorrect"]

            for x in records
        ),

        "isolated_conflicts": sum(

            x["conflict_count"]

            for x in records
        ),

        "A3_grounded_tp": sum(

            x["A3_grounded_tp"]

            for x in records
        ),

        "A4_grounded_tp": sum(

            x["A4_grounded_tp"]

            for x in records
        ),

        "automatic_approval": False,

        "records": records,

        "status": "EXPERIMENT_COMPLETED"
    }

    save(OUTPUT, result)

    print("\n" + "=" * 60)

    print("Experiment: P11-08")

    print("Documents:", len(records))

    print(
        "Expected facts:",
        result["expected_fact_count"]
    )

    for method, values in metrics.items():

        print("\n" + method)

        for key, value in values.items():

            print(key + ":", value)

    print("\nReview workload:")

    for key in [

        "priority_review_count",

        "priority_review_correct",

        "priority_review_incorrect",

        "isolated_conflicts",

        "A3_grounded_tp",

        "A4_grounded_tp",

        "automatic_approval"

    ]:

        print(key + ":", result[key])

    print("Results saved:", OUTPUT)

    print("P11-08: EXPERIMENT_COMPLETED")


# ==========================================
# 7. 命令行入口
# ==========================================

if __name__ == "__main__":

    cli = argparse.ArgumentParser()

    group = cli.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--prepare",
        action="store_true"
    )

    group.add_argument(
        "--run",
        action="store_true"
    )

    args = cli.parse_args()

    if args.prepare:

        prepare()

    else:

        run()
