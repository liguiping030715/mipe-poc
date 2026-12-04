
import re
import json
import hashlib
import unicodedata

from pathlib import Path


class EvidenceError(ValueError):
    pass


def content_hash(data):

    raw = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


def normalize(text):

    text = unicodedata.normalize(
        "NFKC", text
    )

    return "".join(text.split())


class EvidencePipeline:

    def __init__(self, project_id):

        self.project_id = project_id

    # ==========================================
    # 1. 检查原始文件及解析结果的一致性
    # ==========================================

    def validate_document(self, doc, source_dir):

        if doc["project_id"] != self.project_id:
            raise EvidenceError(
                "Cross-project document"
            )

        if doc["verified"] is not False:
            raise EvidenceError(
                "Parsed document cannot be pre-verified"
            )

        name = doc["filename"]

        if Path(name).name != name:
            raise EvidenceError("Invalid filename")

        source = Path(source_dir) / name

        if not source.is_file():
            raise EvidenceError(
                f"Source file missing: {name}"
            )

        actual_hash = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()

        if actual_hash != doc["sha256"]:
            raise EvidenceError(
                "Source file fingerprint mismatch"
            )

        if doc["block_count"] != len(doc["blocks"]):
            raise EvidenceError(
                "Block count mismatch"
            )

        ids = [
            block["block_id"]
            for block in doc["blocks"]
        ]

        if len(ids) != len(set(ids)):
            raise EvidenceError(
                "Duplicate block identifiers"
            )

        return True

    # ==========================================
    # 2. 构建统一候选事实
    # ==========================================

    def make_candidate(
        self,
        doc,
        blocks,
        object_id,
        field,
        value,
        semantic_type
    ):

        body = {
            "project_id": self.project_id,
            "document_id": doc["document_id"],
            "filename": doc["filename"],
            "file_sha256": doc["sha256"],
            "object_id": object_id,
            "field": field,
            "value": value,
            "semantic_type": semantic_type,
            "source_blocks": [
                {
                    "block_id": block["block_id"],
                    "location": block["location"],
                    "content": block["content"]
                }
                for block in blocks
            ],
            "verified": False
        }

        body["candidate_id"] = content_hash(body)

        return body

    # ==========================================
    # 3. Excel结构化事实抽取
    # ==========================================

    def extract_excel(self, doc):

        cells = {
            block["location"]: block
            for block in doc["blocks"]
            if block["kind"] == "cell"
        }

        prefix = "Sheet:Database!"

        # 固定模拟表格接口，先核查表头
        expected_headers = {
            "A1": "object_id",
            "B1": "encryption_enabled",
            "C1": "algorithm"
        }

        for coordinate, expected in (
            expected_headers.items()
        ):

            block = cells.get(prefix + coordinate)

            if (
                block is None
                or block["content"] != expected
            ):
                return []

        candidates = []

        for location, object_block in cells.items():

            match = re.fullmatch(
                r"Sheet:Database!A(\d+)",
                location
            )

            if not match:
                continue

            row = int(match.group(1))

            if row == 1:
                continue

            object_id = object_block["content"]

            if not re.fullmatch(
                r"DB-\d+", object_id
            ):
                continue

            state_block = cells.get(
                prefix + f"B{row}"
            )

            if state_block is not None:

                raw = state_block["content"]

                if raw in ("True", "False"):

                    candidates.append(
                        self.make_candidate(
                            doc,
                            [object_block, state_block],
                            object_id,
                            "encryption_enabled",
                            raw == "True",
                            "CONFIG_DECLARATION"
                        )
                    )

            algorithm_block = cells.get(
                prefix + f"C{row}"
            )

            if algorithm_block is not None:

                candidates.append(
                    self.make_candidate(
                        doc,
                        [object_block, algorithm_block],
                        object_id,
                        "algorithm_name",
                        algorithm_block["content"],
                        "CONFIG_DECLARATION"
                    )
                )

        return candidates

    # ==========================================
    # 4. PDF检测声明抽取
    # ==========================================

    def extract_pdf(self, doc):

        candidates = []

        for block in doc["blocks"]:

            text = block["content"]

            objects = re.findall(
                r"Object:\s*(DB-\d+)",
                text
            )

            states = re.findall(
                r"Encryption configuration:\s*"
                r"(enabled|disabled)\b",
                text,
                flags=re.I
            )

            # 仅支持单页单对象的模拟报告格式
            if len(objects) != 1:
                continue

            if len(states) == 1:

                candidates.append(
                    self.make_candidate(
                        doc,
                        [block],
                        objects[0],
                        "encryption_enabled",
                        states[0].lower() == "enabled",
                        "INSPECTION_DECLARATION"
                    )
                )

        return candidates

    # ==========================================
    # 5. Word设计要求抽取
    # ==========================================

    def extract_word(self, doc):

        candidates = []

        for block in doc["blocks"]:

            if block["kind"] != "paragraph":
                continue

            match = re.search(
                r"(DB-\d+).*?计划采用\s*(SM\d+)",
                block["content"]
            )

            if not match:
                continue

            candidates.append(
                self.make_candidate(
                    doc,
                    [block],
                    match.group(1),
                    "planned_algorithm",
                    match.group(2),
                    "DESIGN_REQUIREMENT"
                )
            )

        return candidates

    # ==========================================
    # 6. OCR截图声明抽取
    # ==========================================

    def extract_image(self, doc):

        text = normalize(
            "\n".join(
                block["content"]
                for block in doc["blocks"]
            )
        )

        objects = re.findall(
            r"对象编号:(DB-\d+)",
            text
        )

        states = re.findall(
            r"存储加密状态:(已启用|未启用)",
            text
        )

        # 当前仅支持单截图单对象
        if len(objects) != 1 or len(states) != 1:
            return []

        return [
            self.make_candidate(
                doc,
                doc["blocks"],
                objects[0],
                "encryption_enabled",
                states[0] == "已启用",
                "SCREENSHOT_DECLARATION"
            )
        ]

    # ==========================================
    # 7. PCAP协议观察结果抽取
    # ==========================================

    def extract_pcap(self, doc):

        candidates = []

        for block in doc["blocks"]:

            observations = block.get(
                "observations", []
            )

            for observation in observations:

                candidates.append(
                    self.make_candidate(
                        doc,
                        [block],
                        None,
                        "protocol_observation",
                        observation,
                        "NETWORK_OBSERVATION"
                    )
                )

        # 没有可信资产映射时，不猜测对象编号
        return candidates

    # ==========================================
    # 8. 统一抽取接口
    # ==========================================

    def extract(self, doc, source_dir):

        self.validate_document(doc, source_dir)

        if doc["parse_status"] == "REVIEW_REQUIRED":
            return []

        file_type = doc["file_type"]

        if file_type == "xlsx":
            return self.extract_excel(doc)

        if file_type == "pdf":
            return self.extract_pdf(doc)

        if file_type == "docx":
            return self.extract_word(doc)

        if file_type in ("png", "jpg", "jpeg"):
            return self.extract_image(doc)

        if file_type in ("pcap", "pcapng"):
            return self.extract_pcap(doc)

        raise EvidenceError(
            "Unsupported evidence format"
        )

    # ==========================================
    # 9. 模拟审批结果转换
    # ==========================================

    def materialize_verified(
        self,
        candidates,
        approvals
    ):

        index = {}

        for item in candidates:

            body = dict(item)
            candidate_id = body.pop("candidate_id")

            if content_hash(body) != candidate_id:
                raise EvidenceError(
                    "Candidate integrity mismatch"
                )

            if item["project_id"] != self.project_id:
                raise EvidenceError(
                    "Cross-project candidate"
                )

            if item["verified"] is not False:
                raise EvidenceError(
                    "Candidate cannot be pre-verified"
                )

            if candidate_id in index:
                raise EvidenceError(
                    "Duplicate candidate"
                )

            index[candidate_id] = item

        verified = []
        seen = set()

        for approval in approvals:

            if approval["project_id"] != self.project_id:
                raise EvidenceError(
                    "Cross-project approval"
                )

            if approval["reviewer_id"] != "DEMO-REVIEWER":
                raise EvidenceError(
                    "Unsupported demo reviewer"
                )

            if approval["decision"] != "APPROVE":
                continue

            cid = approval["candidate_id"]

            if cid not in index:
                raise EvidenceError(
                    "Unknown approval target"
                )

            if cid in seen:
                raise EvidenceError(
                    "Duplicate approval"
                )

            seen.add(cid)

            item = index[cid]

            # 当前仅开放模拟存储加密规则的E01事实
            allowed_types = {
                "CONFIG_DECLARATION",
                "INSPECTION_DECLARATION",
                "SCREENSHOT_DECLARATION"
            }

            if (
                item["semantic_type"] not in allowed_types
                or item["field"] != "encryption_enabled"
                or type(item["value"]) is not bool
                or not item["object_id"]
            ):
                raise EvidenceError(
                    "Candidate not eligible for this rule"
                )

            source_ref = (
                item["document_id"]
                + "/"
                + item["file_sha256"]
                + "/"
                + ";".join(
                    block["location"]
                    for block in item["source_blocks"]
                )
            )

            verified.append({
                "evidence_id": "EV-" + cid,
                "candidate_id": cid,
                "project_id": self.project_id,
                "object_id": item["object_id"],
                "evidence_type": "E01",
                "field": item["field"],
                "value": item["value"],
                "verified": True,
                "reviewer_id": approval["reviewer_id"],
                "review_mode": "synthetic_demo",
                "source_ref": source_ref
            })

        return verified
