
import json
import hashlib
import unicodedata

from pathlib import Path
from importlib.metadata import version

from PIL import Image, ImageDraw, ImageFont

from src.image_parser import (
    ImageParser,
    ImageParseError
)

PROJECT_ID = "PROJECT-DEMO-001"

ROOT = Path("evidence/demo_images")
ROOT.mkdir(parents=True, exist_ok=True)

# ==============================================
# 1. 查找中文字体
# ==============================================

FONT_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/msyh.ttc"),
    Path(
        "/usr/share/fonts/opentype/noto/"
        "NotoSansCJK-Regular.ttc"
    )
]

FONT_PATH = next(
    (p for p in FONT_CANDIDATES if p.is_file()),
    None
)

assert FONT_PATH is not None, (
    "No Chinese font found"
)

font = ImageFont.truetype(
    str(FONT_PATH), 38
)

title_font = ImageFont.truetype(
    str(FONT_PATH), 42
)

# ==============================================
# 2. 生成模拟数据库配置截图
# ==============================================

def create_screenshot(
    filename,
    object_id,
    enabled
):

    image = Image.new(
        "RGB",
        (1200, 650),
        "white"
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (0, 0, 1200, 95),
        fill="#344B65"
    )

    draw.text(
        (40, 18),
        "数据库安全管理系统",
        font=title_font,
        fill="white"
    )

    status = "已启用" if enabled else "未启用"

    lines = [
        f"对象编号：{object_id}",
        f"存储加密状态：{status}",
        f"密码算法：{'SM4' if enabled else '无'}",
        "配置来源：模拟测试环境",
        "本截图仅用于工程验证"
    ]

    for i, text in enumerate(lines):

        y = 140 + i * 85

        color = (
            "#B91C1C"
            if i == 1 and not enabled
            else "#202020"
        )

        draw.text(
            (55, y),
            text,
            font=font,
            fill=color
        )

    path = ROOT / filename

    image.save(path)

    return path


enabled_path = create_screenshot(
    "db01_encryption_enabled.png",
    "DB-01",
    True
)

disabled_path = create_screenshot(
    "db04_encryption_disabled.png",
    "DB-04",
    False
)

blank_path = ROOT / "blank.png"

Image.new(
    "RGB", (1200, 650), "white"
).save(blank_path)

print("Synthetic screenshots created")

# ==============================================
# 3. 执行真正的OCR推理
# ==============================================

parser = ImageParser()

enabled = parser.parse(
    enabled_path,
    PROJECT_ID,
    "IMG-001"
)

disabled = parser.parse(
    disabled_path,
    PROJECT_ID,
    "IMG-002"
)

blank = parser.parse(
    blank_path,
    PROJECT_ID,
    "IMG-BLANK"
)

documents = [enabled, disabled]

for item in documents:

    print("\n" + "=" * 60)
    print("Image:", item["filename"])

    for block in item["blocks"]:

        print(
            block["content"],
            "| Confidence:",
            round(block["confidence"], 4),
            "| Position:",
            block["bbox"]
        )

# ==============================================
# 4. 独立预期值及测试函数
# ==============================================

records = []


def normalize(text):

    text = unicodedata.normalize(
        "NFKC", text
    )

    return "".join(
        text.upper().split()
    )


def all_text(document):

    return normalize(
        "\n".join(
            block["content"]
            for block in document["blocks"]
        )
    )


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


# ==============================================
# 5. OCR内容验证
# ==============================================

check(
    "T01 Chinese title recognition",
    "数据库安全管理系统" in all_text(enabled)
)

check(
    "T02 Enabled object recognition",
    "DB-01" in all_text(enabled)
)

check(
    "T03 Enabled status recognition",
    "存储加密状态:已启用" in all_text(enabled)
)

check(
    "T04 Algorithm recognition",
    "SM4" in all_text(enabled)
)

check(
    "T05 Disabled object recognition",
    "DB-04" in all_text(disabled)
)

check(
    "T06 Disabled status recognition",
    "存储加密状态:未启用" in all_text(disabled)
)

check(
    "T07 Negative status not reversed",
    "已启用" not in all_text(disabled)
)

# ==============================================
# 6. 证据位置及置信度检查
# ==============================================

check(
    "T08 Confidence range",
    all(
        0 <= block["confidence"] <= 1
        for doc in documents
        for block in doc["blocks"]
    )
)


def valid_bbox(doc, block):

    x1, y1, x2, y2 = block["bbox"]

    return (
        0 <= x1 < x2 < doc["width"]
        and
        0 <= y1 < y2 < doc["height"]
    )


check(
    "T09 Bounding box validation",
    all(
        valid_bbox(doc, block)
        for doc in documents
        for block in doc["blocks"]
    )
)

check(
    "T10 Source fingerprints",
    all(
        doc["sha256"]
        == hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        for doc, path in zip(
            documents,
            [enabled_path, disabled_path]
        )
    )
)

check(
    "T11 OCR output remains unverified",
    all(
        doc["verified"] is False
        and all(
            block["verified"] is False
            for block in doc["blocks"]
        )
        for doc in documents
    )
)

# ==============================================
# 7. 异常图片检查
# ==============================================

check(
    "T12 Blank image requires review",
    blank["parse_status"] == "REVIEW_REQUIRED"
)

bad_path = ROOT / "invalid.png"
bad_path.write_bytes(b"not a valid image")

rejected = False

try:

    parser.parse(
        bad_path,
        PROJECT_ID,
        "IMG-INVALID"
    )

except ImageParseError:

    rejected = True

check(
    "T13 Corrupted image rejection",
    rejected
)

# 格式与扩展名不一致
fake_path = ROOT / "fake.jpg"

fake_path.write_bytes(
    enabled_path.read_bytes()
)

rejected = False

try:

    parser.parse(
        fake_path,
        PROJECT_ID,
        "IMG-FAKE"
    )

except ImageParseError:

    rejected = True

check(
    "T14 Extension mismatch rejection",
    rejected
)

# ==============================================
# 8. 生成OCR区域可视化图片
# ==============================================

for doc, path in zip(
    documents,
    [enabled_path, disabled_path]
):

    with Image.open(path) as source:

        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)

    for block in doc["blocks"]:

        color = (
            "orange"
            if block["low_confidence"]
            else "green"
        )

        draw.rectangle(
            block["bbox"],
            outline=color,
            width=3
        )

    image.save(
        ROOT / f"{path.stem}_ocr.png"
    )

# ==============================================
# 9. 保存解析及实验结果
# ==============================================

Path("results").mkdir(exist_ok=True)

Path(
    "results/p8_06_parsed_images.json"
).write_text(
    json.dumps(
        documents,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

confidences = [
    block["confidence"]
    for doc in documents
    for block in doc["blocks"]
]

result = {
    "experiment": "P8-06",
    "mode": "synthetic_image_test",
    "engine": "RapidOCR",
    "rapidocr_version": version("rapidocr"),
    "onnxruntime_version": version("onnxruntime"),
    "documents": len(documents),
    "total_blocks": len(confidences),
    "mean_ocr_confidence": (
        sum(confidences) / len(confidences)
    ),
    "low_confidence_blocks": sum(
        block["low_confidence"]
        for doc in documents
        for block in doc["blocks"]
    ),
    "verified_documents": 0,
    "tests": records,
    "total_tests": len(records),
    "passed_tests": sum(
        record["passed"]
        for record in records
    ),
    "status": "PASS"
}

Path(
    "results/p8_06_image_test.json"
).write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Documents:", len(documents))
print("Total OCR blocks:", len(confidences))
print(
    "Mean OCR confidence:",
    round(result["mean_ocr_confidence"], 4)
)
print(
    "Low confidence blocks:",
    result["low_confidence_blocks"]
)
print("Verified documents: 0")

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("P8-06 Image parsing: PASS")
