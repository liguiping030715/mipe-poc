
import hashlib
import io
import zipfile

from pathlib import Path

from pypdf import PdfReader
from docx import Document
from openpyxl import load_workbook


class DocumentParseError(ValueError):
    pass


class DocumentParser:

    SUPPORTED = {".pdf", ".docx", ".xlsx"}

    MAX_FILE_BYTES = 20 * 1024**2
    MAX_UNCOMPRESSED_BYTES = 100 * 1024**2
    MAX_BLOCKS = 20000
    MAX_PAGES = 200

    # ==============================================
    # 1. 统一文档解析入口
    # ==============================================

    def parse(self, path, project_id, document_id):

        path = Path(path)

        if not path.is_file():
            raise DocumentParseError("File not found")

        if not project_id or not document_id:
            raise DocumentParseError("Missing identity")

        suffix = path.suffix.lower()

        if suffix not in self.SUPPORTED:
            raise DocumentParseError(
                "Unsupported file type"
            )

        if path.stat().st_size > self.MAX_FILE_BYTES:
            raise DocumentParseError("File too large")

        # 读取固定文件快照，保证哈希与解析内容一致
        with path.open("rb") as f:
            raw = f.read(self.MAX_FILE_BYTES + 1)

        if len(raw) > self.MAX_FILE_BYTES:
            raise DocumentParseError("File too large")

        digest = hashlib.sha256(raw).hexdigest()

        blocks = []
        warnings = []

        def add_block(location, content, kind):

            if content is None:
                return

            content = str(content).strip()

            if not content:
                return

            if len(blocks) >= self.MAX_BLOCKS:
                raise DocumentParseError(
                    "Too many document blocks"
                )

            blocks.append({
                "block_id": (
                    f"{document_id}-B{len(blocks)+1:04d}"
                ),
                "location": location,
                "content": content,
                "kind": kind
            })

        try:

            if suffix == ".pdf":

                self._parse_pdf(
                    raw, add_block, warnings
                )

            elif suffix == ".docx":

                self._check_zip(raw)

                self._parse_docx(
                    raw, add_block, warnings
                )

            elif suffix == ".xlsx":

                self._check_zip(raw)

                self._parse_xlsx(
                    raw, add_block, warnings
                )

        except DocumentParseError:
            raise

        except Exception as error:

            raise DocumentParseError(
                f"Parser failed: {type(error).__name__}"
            ) from error

        if not blocks:
            status = "REVIEW_REQUIRED"

        elif warnings:
            status = "PARSED_WITH_WARNINGS"

        else:
            status = "PARSED"

        return {
            "document_id": document_id,
            "project_id": project_id,
            "filename": path.name,
            "file_type": suffix[1:],
            "size_bytes": len(raw),
            "sha256": digest,
            "parse_status": status,
            "verified": False,
            "warnings": warnings,
            "block_count": len(blocks),
            "blocks": blocks
        }

    # ==============================================
    # 2. Office压缩文件基础大小检查
    # ==============================================

    def _check_zip(self, raw):

        with zipfile.ZipFile(io.BytesIO(raw)) as archive:

            total = sum(
                item.file_size
                for item in archive.infolist()
            )

            if total > self.MAX_UNCOMPRESSED_BYTES:

                raise DocumentParseError(
                    "Uncompressed file too large"
                )

    # ==============================================
    # 3. PDF解析
    # ==============================================

    def _parse_pdf(self, raw, add_block, warnings):

        reader = PdfReader(io.BytesIO(raw))

        if reader.is_encrypted:
            raise DocumentParseError(
                "Encrypted PDF is not supported"
            )

        if len(reader.pages) > self.MAX_PAGES:
            raise DocumentParseError("Too many pages")

        for i, page in enumerate(reader.pages, 1):

            text = page.extract_text() or ""

            if not text.strip():

                warnings.append(
                    f"Page {i}: no extractable text; "
                    "OCR or manual review required"
                )

                continue

            add_block(
                f"Page:{i}",
                text,
                "page_text"
            )

    # ==============================================
    # 4. Word解析
    # ==============================================

    def _parse_docx(self, raw, add_block, warnings):

        doc = Document(io.BytesIO(raw))

        for i, paragraph in enumerate(
            doc.paragraphs, 1
        ):

            add_block(
                f"Paragraph:{i}",
                paragraph.text,
                "paragraph"
            )

        for t, table in enumerate(doc.tables, 1):

            for r, row in enumerate(table.rows, 1):

                for c, cell in enumerate(row.cells, 1):

                    add_block(
                        f"Table:{t}/Row:{r}/Cell:{c}",
                        cell.text,
                        "table_cell"
                    )

        if len(doc.inline_shapes) > 0:

            warnings.append(
                "Embedded images require separate review"
            )

    # ==============================================
    # 5. Excel解析
    # ==============================================

    def _parse_xlsx(self, raw, add_block, warnings):

        workbook = load_workbook(
            io.BytesIO(raw),
            read_only=True,
            data_only=False,
            keep_links=False
        )

        try:

            for sheet in workbook.worksheets:

                if sheet.sheet_state != "visible":

                    warnings.append(
                        f"Hidden sheet skipped: {sheet.title}"
                    )

                    continue

                dimensions_unknown = (
                    sheet.max_row is None
                    or sheet.max_column is None
                )

                if dimensions_unknown:

                    warnings.append(
                        f"Worksheet dimensions inferred while reading: {sheet.title}"
                    )

                if (
                    not dimensions_unknown
                    and sheet.max_row * sheet.max_column
                    > self.MAX_BLOCKS
                ):

                    raise DocumentParseError(
                        "Worksheet too large"
                    )

                max_width = 0

                for row_number, row in enumerate(sheet.iter_rows(), 1):

                    # Some valid XLSX exporters omit worksheet dimensions.
                    # Infer the occupied rectangle incrementally, keeping the
                    # same size bound even for sparse or all-empty rows.
                    max_width = max(max_width, len(row))
                    if row_number * max(1, max_width) > self.MAX_BLOCKS:
                        raise DocumentParseError("Worksheet too large")

                    for cell in row:

                        if cell.value is None:
                            continue

                        location = (
                            f"Sheet:{sheet.title}"
                            f"!{cell.coordinate}"
                        )

                        if cell.data_type == "f":

                            warnings.append(
                                f"Formula not evaluated: {location}"
                            )

                            add_block(
                                location,
                                cell.value,
                                "formula"
                            )

                        else:

                            add_block(
                                location,
                                cell.value,
                                "cell"
                            )

        finally:

            workbook.close()
