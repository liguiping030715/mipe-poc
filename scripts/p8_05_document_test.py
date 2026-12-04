
import json
import hashlib

from pathlib import Path

from docx import Document
from openpyxl import Workbook
from reportlab.pdfgen import canvas

from src.document_parser import (
    DocumentParser,
    DocumentParseError
)

PROJECT_ID = "PROJECT-DEMO-001"

ROOT = Path("evidence/demo_documents")
ROOT.mkdir(parents=True, exist_ok=True)

OUTPUT = Path("results")
OUTPUT.mkdir(exist_ok=True)

# ==============================================
# 1. 生成真实PDF文件
# ==============================================

pdf_path = ROOT / "inspection_report.pdf"

pdf = canvas.Canvas(str(pdf_path))

# 使用英文模拟内容，避免PDF中文字体问题
pdf.drawString(
    60, 780, "Synthetic inspection report"
)

pdf.drawString(
    60, 750, "Object: DB-01"
)

pdf.drawString(
    60, 720, "Encryption configuration: enabled"
)

pdf.drawString(
    60, 690, "Algorithm: SM4"
)

pdf.showPage()

pdf.drawString(
    60, 780, "Object: DB-04"
)

pdf.drawString(
    60, 750, "Encryption configuration: disabled"
)

pdf.save()

print("PDF fixture created")

# ==============================================
# 2. 生成真实Word文件
# ==============================================

docx_path = ROOT / "crypto_application_plan.docx"

doc = Document()

doc.add_heading(
    "模拟密码应用方案",
    level=1
)

doc.add_paragraph(
    "本文件仅用于PoC工程测试，非实际项目材料。"
)

doc.add_paragraph(
    "数据库DB-01计划采用SM4实施数据存储加密。"
)

table = doc.add_table(rows=1, cols=3)

headers = ["测评对象", "计划算法", "用途"]

for i, text in enumerate(headers):
    table.rows[0].cells[i].text = text

for obj in ["DB-01", "DB-02", "DB-03", "DB-04"]:

    cells = table.add_row().cells

    cells[0].text = obj
    cells[1].text = "SM4"
    cells[2].text = "存储加密"

doc.save(docx_path)

print("Word fixture created")

# ==============================================
# 3. 生成真实Excel文件
# ==============================================

xlsx_path = ROOT / "database_config.xlsx"

wb = Workbook()

sheet = wb.active
sheet.title = "Database"

sheet.append([
    "object_id",
    "encryption_enabled",
    "algorithm"
])

sheet.append(["DB-01", True, "SM4"])
sheet.append(["DB-02", True, "SM4"])
sheet.append(["DB-03", True, "SM4"])
sheet.append(["DB-04", False, None])

# 添加公式，用于测试是否会被误当成事实
sheet["D2"] = "=1+1"

wb.save(xlsx_path)
wb.close()

print("Excel fixture created")

# ==============================================
# 4. 执行真实文件解析
# ==============================================

parser = DocumentParser()

documents = [
    parser.parse(pdf_path, PROJECT_ID, "DOC-001"),
    parser.parse(docx_path, PROJECT_ID, "DOC-002"),
    parser.parse(xlsx_path, PROJECT_ID, "DOC-003")
]

records = []


def check(name, passed):

    records.append({
        "test": name,
        "passed": bool(passed)
    })

    print(
        name,
        ": PASS" if passed else ": FAIL"
    )

    assert passed, name


pdf_result, word_result, excel_result = documents

# ==============================================
# 5. PDF内容及页码定位验证
# ==============================================

check(
    "T01 PDF text extraction",
    any(
        "Algorithm: SM4" in block["content"]
        for block in pdf_result["blocks"]
    )
)

check(
    "T02 PDF page attribution",
    any(
        block["location"] == "Page:2"
        and "disabled" in block["content"]
        for block in pdf_result["blocks"]
    )
)

# ==============================================
# 6. Word正文及表格验证
# ==============================================

check(
    "T03 Word paragraph extraction",
    any(
        block["kind"] == "paragraph"
        and "计划采用SM4" in block["content"]
        for block in word_result["blocks"]
    )
)

check(
    "T04 Word table extraction",
    any(
        block["kind"] == "table_cell"
        and block["content"] == "DB-04"
        for block in word_result["blocks"]
    )
)

check(
    "T05 Word table attribution",
    any(
        block["location"] == "Table:1/Row:5/Cell:1"
        and block["content"] == "DB-04"
        for block in word_result["blocks"]
    )
)

# ==============================================
# 7. Excel内容及来源定位验证
# ==============================================

check(
    "T06 Excel cell extraction",
    any(
        block["location"] == "Sheet:Database!A5"
        and block["content"] == "DB-04"
        for block in excel_result["blocks"]
    )
)

check(
    "T07 Excel negative configuration",
    any(
        block["location"] == "Sheet:Database!B5"
        and block["content"] == "False"
        for block in excel_result["blocks"]
    )
)

check(
    "T08 Formula isolation",
    any(
        block["kind"] == "formula"
        and block["location"] == "Sheet:Database!D2"
        for block in excel_result["blocks"]
    )
    and bool(excel_result["warnings"])
)

# ==============================================
# 8. 文件来源与核查状态
# ==============================================

for path, result in zip(
    [pdf_path, docx_path, xlsx_path],
    documents
):

    expected = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert result["sha256"] == expected

check(
    "T09 File fingerprint verification",
    True
)

check(
    "T10 Project attribution",
    all(
        item["project_id"] == PROJECT_ID
        for item in documents
    )
)

check(
    "T11 Parsed documents remain unverified",
    all(
        item["verified"] is False
        for item in documents
    )
)

block_ids = [
    block["block_id"]
    for document in documents
    for block in document["blocks"]
]

check(
    "T12 Unique block identifiers",
    len(block_ids) == len(set(block_ids))
)

# ==============================================
# 9. 空白PDF测试
# ==============================================

blank_path = ROOT / "blank_document.pdf"

pdf = canvas.Canvas(str(blank_path))
pdf.showPage()
pdf.save()

blank_result = parser.parse(
    blank_path,
    PROJECT_ID,
    "DOC-BLANK"
)

check(
    "T13 PDF without text requires review",
    blank_result["parse_status"] == "REVIEW_REQUIRED"
    and blank_result["verified"] is False
    and bool(blank_result["warnings"])
)

# ==============================================
# 10. 损坏文件测试
# ==============================================

bad_path = ROOT / "invalid.pdf"
bad_path.write_bytes(b"invalid pdf content")

rejected = False

try:

    parser.parse(
        bad_path,
        PROJECT_ID,
        "DOC-INVALID"
    )

except DocumentParseError:

    rejected = True

check(
    "T14 Corrupted file rejection",
    rejected
)

# ==============================================
# 11. 不支持的文件类型
# ==============================================

unknown_path = ROOT / "unsupported.txt"

unknown_path.write_text(
    "Synthetic content",
    encoding="utf-8"
)

rejected = False

try:

    parser.parse(
        unknown_path,
        PROJECT_ID,
        "DOC-UNKNOWN"
    )

except DocumentParseError:

    rejected = True

check(
    "T15 Unsupported file rejection",
    rejected
)

# ==============================================
# 12. 保存文档解析结果
# ==============================================

parsed_path = (
    OUTPUT / "p8_05_parsed_documents.json"
)

parsed_path.write_text(
    json.dumps(
        documents,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

result = {
    "experiment": "P8-05",
    "mode": "synthetic_document_test",
    "documents": len(documents),
    "total_blocks": sum(
        item["block_count"]
        for item in documents
    ),
    "verified_documents": sum(
        item["verified"]
        for item in documents
    ),
    "tests": records,
    "passed_tests": sum(
        item["passed"]
        for item in records
    ),
    "total_tests": len(records),
    "status": "PASS"
}

(OUTPUT / "p8_05_document_test.json").write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)

for item in documents:

    print(
        item["filename"],
        "| Blocks:", item["block_count"],
        "| Status:", item["parse_status"]
    )

print("Documents:", len(documents))
print("Verified documents:", result["verified_documents"])
print("Total blocks:", result["total_blocks"])

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("P8-05 Document parsing: PASS")
