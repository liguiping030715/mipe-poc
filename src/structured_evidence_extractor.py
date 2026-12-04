
import re
import unicodedata

from collections import defaultdict


# ==========================================
# 1. 字段名称映射
# ==========================================

HEADER_ALIASES = {

    "object_id": {
        "object_id",
        "数据库实例编号",
        "数据库编号",
        "对象编号",
        "实例编号"
    },

    "encryption_enabled": {
        "encryption_enabled",
        "存储加密状态",
        "静态数据加密",
        "存储加密",
        "tde status",
        "tde状态"
    }
}


TRUE_VALUES = {
    "true",
    "已启用",
    "开启",
    "启用",
    "on",
    "enabled"
}


FALSE_VALUES = {
    "false",
    "未启用",
    "关闭",
    "off",
    "disabled"
}


# ==========================================
# 2. 文本标准化
# ==========================================

def normalize_text(value):

    if value is None:
        return ""

    text = unicodedata.normalize(
        "NFKC",
        str(value)
    )

    return text.strip().casefold()


def normalize_header(value):

    text = normalize_text(value)

    for field, aliases in HEADER_ALIASES.items():

        if text in aliases:
            return field

    return None


# ==========================================
# 3. 加密状态标准化
# ==========================================

def normalize_state(value):

    if type(value) is bool:
        return value

    text = normalize_text(value)

    if text in TRUE_VALUES:
        return True

    if text in FALSE_VALUES:
        return False

    # 未知值绝不自动转换成False

    return None


# ==========================================
# 4. Excel位置解析
# ==========================================

CELL_PATTERN = re.compile(
    r"^Sheet:(.+)!([A-Z]+)([1-9][0-9]*)$"
)


def parse_cell_location(location):

    matched = CELL_PATTERN.fullmatch(
        str(location)
    )

    if matched is None:
        return None

    sheet, column, row = matched.groups()

    return (
        sheet,
        column,
        int(row)
    )


# ==========================================
# 5. 数据库对象编号校验
# ==========================================

def normalize_object_id(value):

    text = normalize_text(value).upper()

    # 当前PoC仅支持DB编号形式。
    # 后续通过项目资产清单扩展。

    if re.fullmatch(r"DB-[0-9]+", text):
        return text

    return None


# ==========================================
# 6. 来源位置记录
# ==========================================

def source_block(block):

    return {
        "block_id": block["block_id"],
        "location": block["location"],
        "content": block["content"]
    }


# ==========================================
# 7. 增强结构化抽取器
# ==========================================

class StructuredEvidenceExtractor:

    def extract(self, parsed):

        # 本阶段只处理Excel结构化材料

        if not parsed["filename"].lower().endswith(
            ".xlsx"
        ):
            return []

        sheets = defaultdict(
            lambda: defaultdict(dict)
        )

        # ----------------------------------
        # A. 根据来源位置恢复表格结构
        # ----------------------------------

        for block in parsed["blocks"]:

            # 公式不得作为已确认状态

            if block.get("kind") != "cell":
                continue

            location = parse_cell_location(
                block["location"]
            )

            if location is None:
                continue

            sheet, column, row = location

            if column in sheets[sheet][row]:
                raise ValueError(
                    "Duplicate Excel cell location"
                )

            sheets[sheet][row][column] = block

        candidates = []

        # ----------------------------------
        # B. 遍历所有工作表
        # ----------------------------------

        for sheet_name, rows in sheets.items():

            # 明确标记为规划或设计的工作表
            # 不用于当前实际配置状态抽取

            normalized_sheet = normalize_text(
                sheet_name
            )

            if any(
                word in normalized_sheet
                for word in [
                    "计划",
                    "规划",
                    "设计",
                    "拟建",
                    "预期"
                ]
            ):
                continue

            header_candidates = []

            # ------------------------------
            # C. 动态定位表头
            # ------------------------------

            for row_number in sorted(rows):

                recognized = defaultdict(list)

                for column, block in (
                    rows[row_number].items()
                ):

                    field = normalize_header(
                        block["content"]
                    )

                    if field is not None:

                        recognized[field].append(
                            column
                        )

                # 要求对象编号与状态字段
                # 同时出现且无歧义

                if (
                    len(
                        recognized["object_id"]
                    ) == 1

                    and len(
                        recognized[
                            "encryption_enabled"
                        ]
                    ) == 1
                ):

                    header_candidates.append({

                        "row": row_number,

                        "object_column":
                            recognized[
                                "object_id"
                            ][0],

                        "state_column":
                            recognized[
                                "encryption_enabled"
                            ][0]
                    })

            # 多个候选表头暂不自动推断

            if len(header_candidates) != 1:
                continue

            header = header_candidates[0]

            header_row = header["row"]

            object_column = header[
                "object_column"
            ]

            state_column = header[
                "state_column"
            ]

            # ------------------------------
            # D. 读取表头之后的数据行
            # ------------------------------

            for row_number in sorted(rows):

                if row_number <= header_row:
                    continue

                row = rows[row_number]

                object_block = row.get(
                    object_column
                )

                state_block = row.get(
                    state_column
                )

                if (
                    object_block is None
                    or state_block is None
                ):
                    continue

                object_id = normalize_object_id(
                    object_block["content"]
                )

                if object_id is None:
                    continue

                state = normalize_state(
                    state_block["content"]
                )

                if state is None:
                    continue

                # --------------------------
                # E. 构造候选事实
                # --------------------------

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
                        object_id,

                    "field":
                        "encryption_enabled",

                    "value":
                        state,

                    "semantic_type":
                        "CONFIG_DECLARATION",

                    "source_blocks": [

                        source_block(
                            rows[header_row][
                                object_column
                            ]
                        ),

                        source_block(
                            rows[header_row][
                                state_column
                            ]
                        ),

                        source_block(
                            object_block
                        ),

                        source_block(
                            state_block
                        )
                    ],

                    "extraction_method":
                        "STRUCTURED_V2",

                    "verified":
                        False
                }

                candidates.append(candidate)

        return candidates
