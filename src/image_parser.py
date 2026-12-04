
import io
import math
import hashlib
import time

from pathlib import Path

import numpy as np
from PIL import Image
from rapidocr import RapidOCR, EngineType


class ImageParseError(ValueError):
    pass


class ImageParser:

    SUPPORTED = {
        ".png": "PNG",
        ".jpg": "JPEG",
        ".jpeg": "JPEG"
    }

    MAX_FILE_BYTES = 20 * 1024**2
    MAX_PIXELS = 16_000_000
    MAX_BLOCKS = 5000

    # PoC低置信度标记阈值，尚未经过校准
    REVIEW_THRESHOLD = 0.90

    def __init__(self):

        self.engine = RapidOCR(
            params={
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Cls.engine_type": EngineType.ONNXRUNTIME,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Global.text_score": 0.3
            }
        )

    def parse(
        self,
        path,
        project_id,
        document_id
    ):

        path = Path(path)

        if not path.is_file():
            raise ImageParseError("File not found")

        if not project_id or not document_id:
            raise ImageParseError("Missing identity")

        suffix = path.suffix.lower()

        if suffix not in self.SUPPORTED:
            raise ImageParseError(
                "Unsupported image format"
            )

        if path.stat().st_size > self.MAX_FILE_BYTES:
            raise ImageParseError("Image file too large")

        # 读取固定快照，确保哈希与识别内容一致
        with path.open("rb") as f:

            raw = f.read(self.MAX_FILE_BYTES + 1)

        if len(raw) > self.MAX_FILE_BYTES:
            raise ImageParseError("Image file too large")

        digest = hashlib.sha256(raw).hexdigest()

        # 验证图片格式、尺寸及内容
        try:

            with Image.open(io.BytesIO(raw)) as image:

                if image.format != self.SUPPORTED[suffix]:

                    raise ImageParseError(
                        "Image extension mismatch"
                    )

                width, height = image.size

                if (
                    width <= 0
                    or height <= 0
                    or width * height > self.MAX_PIXELS
                ):

                    raise ImageParseError(
                        "Invalid image dimensions"
                    )

                if getattr(image, "n_frames", 1) != 1:

                    raise ImageParseError(
                        "Multi-frame image unsupported"
                    )

                orientation = image.getexif().get(274, 1)

                if orientation != 1:

                    raise ImageParseError(
                        "Image orientation requires review"
                    )

                image.load()

                # 转换为OCR所使用的BGR图像数组
                rgb = np.asarray(
                    image.convert("RGB")
                )

                bgr = rgb[:, :, ::-1].copy()

        except ImageParseError:
            raise

        except Exception as error:

            raise ImageParseError(
                f"Image decoding failed: "
                f"{type(error).__name__}"
            ) from error

        # 执行本地OCR
        start = time.perf_counter()

        result = self.engine(
            bgr,
            use_det=True,
            use_cls=False,
            use_rec=True
        )

        elapsed = time.perf_counter() - start

        blocks = []
        warnings = []

        boxes = result.boxes
        texts = result.txts
        scores = result.scores

        if texts is None or len(texts) == 0:

            warnings.append(
                "No recognizable text; manual review required"
            )

        else:

            if boxes is None or scores is None:
                raise ImageParseError("Incomplete OCR output")

            if not (
                len(boxes) == len(texts) == len(scores)
            ):
                raise ImageParseError("OCR output mismatch")

            if len(texts) > self.MAX_BLOCKS:
                raise ImageParseError("Too many text blocks")

            for box, text, score in zip(
                boxes, texts, scores
            ):

                text = str(text).strip()

                if not text:
                    continue

                score = float(score)

                if not (
                    math.isfinite(score)
                    and 0 <= score <= 1
                ):

                    raise ImageParseError(
                        "Invalid OCR confidence"
                    )

                points = np.asarray(
                    box, dtype=float
                )

                if (
                    points.shape != (4, 2)
                    or not np.isfinite(points).all()
                ):

                    raise ImageParseError(
                        "Invalid OCR coordinates"
                    )

                # 截断轻微越界坐标至图片范围
                points[:, 0] = np.clip(
                    points[:, 0], 0, width - 1
                )

                points[:, 1] = np.clip(
                    points[:, 1], 0, height - 1
                )

                polygon = np.rint(
                    points
                ).astype(int).tolist()

                x1 = min(p[0] for p in polygon)
                y1 = min(p[1] for p in polygon)
                x2 = max(p[0] for p in polygon)
                y2 = max(p[1] for p in polygon)

                if x2 <= x1 or y2 <= y1:

                    warnings.append(
                        "Invalid text region skipped"
                    )

                    continue

                block_id = (
                    f"{document_id}-B"
                    f"{len(blocks)+1:04d}"
                )

                low_confidence = (
                    score < self.REVIEW_THRESHOLD
                )

                if low_confidence:

                    warnings.append(
                        f"{block_id}: low OCR confidence"
                    )

                blocks.append({
                    "block_id": block_id,
                    "location": (
                        f"Image:({x1},{y1},{x2},{y2})"
                    ),
                    "kind": "ocr_text",
                    "content": text,
                    "confidence": score,
                    "polygon": polygon,
                    "bbox": [x1, y1, x2, y2],
                    "low_confidence": low_confidence,
                    "verified": False
                })

        if not blocks:

            status = "REVIEW_REQUIRED"

        elif warnings:

            status = "PARSED_WITH_WARNINGS"

        else:

            status = "PARSED"

        # 所有OCR结果仍然属于未经核查的文档声明
        return {
            "document_id": document_id,
            "project_id": project_id,
            "filename": path.name,
            "file_type": suffix[1:],
            "size_bytes": len(raw),
            "sha256": digest,
            "width": width,
            "height": height,
            "parser": "RapidOCR",
            "parse_status": status,
            "parse_seconds": round(elapsed, 4),
            "verified": False,
            "warnings": warnings,
            "block_count": len(blocks),
            "blocks": blocks
        }
