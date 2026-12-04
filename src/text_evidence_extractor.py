
import re
import unicodedata


# ==========================================
# 1. 支持的当前状态表达
# ==========================================

POSITIVE_STATES = {
    "已启用",
    "已经启用",
    "已开启",
    "启用",
    "开启"
}

NEGATIVE_STATES = {
    "尚未启用",
    "未启用",
    "尚未开启",
    "未开启",
    "已关闭",
    "关闭"
}

ALL_STATES = sorted(
    POSITIVE_STATES | NEGATIVE_STATES,
    key=lambda x: (-len(x), x)
)

STATE_PATTERN = "|".join(
    re.escape(state)
    for state in ALL_STATES
)


# ==========================================
# 2. 当前实际状态的完整句式
#
# 不匹配任意包含“加密”的段落。
# ==========================================

CURRENT_STATE_PATTERN = re.compile(

    r"(?:(?:经现场核查|经核查|经检查)"
    r"[，,：:]\s*)?"

    r"(?:数据库实例|数据库)?\s*"

    r"(?P<object_id>DB-[0-9]+)\s*"

    r"(?:的)?\s*"

    r"(?:目前|当前|现阶段)?\s*"

    rf"(?P<state>{STATE_PATTERN})\s*"

    r"存储加密"

    r"(?:功能|机制|措施|保护)?"

    r"(?:[，,]\s*"

    r"(?:相关)?(?:业务|重要)?数据"

    r"(?P<corroboration>未实施|已实施)"

    r"存储加密保护)?"

    r"[。.!！]?"
)


OBJECT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])DB-[0-9]+(?![A-Za-z0-9_-])",
    re.IGNORECASE | re.ASCII
)


# ==========================================
# 3. 明确排除的语义
# ==========================================

BLOCKED_EXPRESSIONS = [

    "计划",
    "拟采用",
    "拟建设",
    "拟启用",
    "后续",
    "将启用",
    "应当",
    "应该",
    "要求",
    "建议",
    "假设",
    "如果",
    "若",
    "尚未核查",
    "未完成核查",
    "不能确认",
    "无法确认",
    "待确认",
    "未知",
    "不确定",
    "是否",
    "并非",
    "不是",
    "测试示例"
]


def normalize_text(value):

    return unicodedata.normalize(
        "NFKC",
        str(value)
    ).strip()


# ==========================================
# 4. 单段落事实识别
# ==========================================

def extract_current_state(text):

    text = normalize_text(text)

    if not text:
        return None

    # 排除未来计划、要求、假设及未知状态

    if any(
        phrase in text
        for phrase in BLOCKED_EXPRESSIONS
    ):
        return None

    # 当前只接受单个明确对象

    objects = {
        item.upper()
        for item in OBJECT_PATTERN.findall(text)
    }

    if len(objects) != 1:
        return None

    # 完整句式匹配，避免截取部分文本
    # 造成否定、引用等语义丢失。

    matched = CURRENT_STATE_PATTERN.fullmatch(
        text
    )

    if matched is None:
        return None

    object_id = matched.group(
        "object_id"
    )

    state = matched.group("state")

    value = state in POSITIVE_STATES

    # 如果同一段落存在补充状态说明，
    # 检查其是否与前面的事实一致。

    corroboration = matched.group(
        "corroboration"
    )

    if corroboration is not None:

        corroboration_value = (
            corroboration == "已实施"
        )

        if corroboration_value != value:
            return None

    return {
        "object_id": object_id,
        "field": "encryption_enabled",
        "value": value
    }


# ==========================================
# 5. 文档级候选事实抽取
# ==========================================

class TextEvidenceExtractor:

    def extract(self, parsed):

        # 当前只处理Word正文段落
        # 不对表格、PDF或OCR文本
        # 默认复用相同语义假设。

        if not parsed["filename"].lower().endswith(
            ".docx"
        ):
            return []

        candidates = []

        for block in parsed["blocks"]:

            location = block.get(
                "location",
                ""
            )

            if not re.fullmatch(
                r"Paragraph:[1-9][0-9]*",
                location
            ):
                continue

            fact = extract_current_state(
                block["content"]
            )

            if fact is None:
                continue

            candidate = {

                "project_id":
                    parsed["project_id"],

                "document_id":
                    parsed["document_id"],

                "filename":
                    parsed["filename"],

                "file_sha256":
                    parsed["sha256"],

                "object_id":
                    fact["object_id"],

                "field":
                    fact["field"],

                "value":
                    fact["value"],

                "semantic_type":
                    "INSPECTION_DECLARATION",

                "source_blocks": [
                    {
                        "block_id":
                            block["block_id"],

                        "location":
                            block["location"],

                        "content":
                            block["content"]
                    }
                ],

                "extraction_method":
                    "TEXT_RULE_V1",

                "verified":
                    False
            }

            candidates.append(candidate)

        return candidates
