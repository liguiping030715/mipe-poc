
import csv
import io
import time
import shutil
import hashlib
import tempfile
import subprocess

from pathlib import Path


class PcapParseError(ValueError):
    pass


class PcapParser:

    MAX_FILE_BYTES = 20 * 1024**2
    MAX_PACKETS = 10000
    TIMEOUT = 60

    SUPPORTED = {".pcap", ".pcapng"}

    PCAP_MAGIC = {
        bytes.fromhex("a1b2c3d4"),
        bytes.fromhex("d4c3b2a1"),
        bytes.fromhex("a1b23c4d"),
        bytes.fromhex("4d3cb2a1")
    }

    PCAPNG_MAGIC = bytes.fromhex("0a0d0d0a")

    FIELDS = [
        "frame.number",
        "frame.time_relative",
        "frame.len",
        "frame.protocols",
        "ip.src",
        "ip.dst",
        "ipv6.src",
        "ipv6.dst",
        "tcp.srcport",
        "tcp.dstport",
        "udp.srcport",
        "udp.dstport",
        "http.request.method",
        "http.response.code",
        "tls.record.content_type",
        "tls.record.version",
        "tls.handshake.type",
        "tls.handshake.version",
        "tls.handshake.ciphersuite"
    ]

    def __init__(self):

        self.tshark = shutil.which("tshark")

        if not self.tshark:
            raise PcapParseError(
                "TShark is not installed"
            )

    # ==========================================
    # 1. 文件读取及格式检查
    # ==========================================

    def parse(
        self,
        path,
        project_id,
        document_id
    ):

        path = Path(path)

        if not path.is_file():
            raise PcapParseError("File not found")

        if not project_id or not document_id:
            raise PcapParseError("Missing identity")

        suffix = path.suffix.lower()

        if suffix not in self.SUPPORTED:
            raise PcapParseError(
                "Unsupported capture format"
            )

        if path.stat().st_size > self.MAX_FILE_BYTES:
            raise PcapParseError("Capture too large")

        with path.open("rb") as f:
            raw = f.read(self.MAX_FILE_BYTES + 1)

        if len(raw) > self.MAX_FILE_BYTES:
            raise PcapParseError("Capture too large")

        magic = raw[:4]

        if suffix == ".pcap":
            if magic not in self.PCAP_MAGIC:
                raise PcapParseError(
                    "Invalid PCAP header"
                )

        elif suffix == ".pcapng":
            if magic != self.PCAPNG_MAGIC:
                raise PcapParseError(
                    "Invalid PCAPNG header"
                )

        digest = hashlib.sha256(raw).hexdigest()

        # 使用固定文件快照进行解析
        start = time.perf_counter()

        with tempfile.TemporaryDirectory() as temp:

            snapshot = Path(temp) / (
                "capture" + suffix
            )

            snapshot.write_bytes(raw)

            rows = self._run_tshark(snapshot)

        elapsed = time.perf_counter() - start

        # ======================================
        # 2. 提取结构化协议记录
        # ======================================

        blocks = []
        warnings = []

        statistics = {
            "total_packets": len(rows),
            "tcp_packets": 0,
            "udp_packets": 0,
            "http_packets": 0,
            "tls_packets": 0,
            "tls_client_hello": 0,
            "tls_server_hello": 0
        }

        for row in rows:

            protocols = set(
                row["frame.protocols"].split(":")
            )

            frame = int(row["frame.number"])

            if "tcp" in protocols:
                statistics["tcp_packets"] += 1

            if "udp" in protocols:
                statistics["udp_packets"] += 1

            is_http = (
                "http" in protocols
                or bool(row["http.request.method"])
                or bool(row["http.response.code"])
            )

            is_tls = (
                "tls" in protocols
                or bool(row["tls.handshake.type"])
                or bool(row["tls.record.content_type"])
            )

            if is_http:
                statistics["http_packets"] += 1

            if is_tls:
                statistics["tls_packets"] += 1

            handshake_types = set(
                row["tls.handshake.type"].split(",")
            )

            if "1" in handshake_types:
                statistics["tls_client_hello"] += 1

            if "2" in handshake_types:
                statistics["tls_server_hello"] += 1

            observations = []

            if is_http:
                observations.append("HTTP_OBSERVED")

            if is_tls:
                observations.append("TLS_OBSERVED")

            if "1" in handshake_types:
                observations.append(
                    "TLS_CLIENT_HELLO_OBSERVED"
                )

            if "2" in handshake_types:
                observations.append(
                    "TLS_SERVER_HELLO_OBSERVED"
                )

            src = row["ip.src"] or row["ipv6.src"]
            dst = row["ip.dst"] or row["ipv6.dst"]

            src_port = (
                row["tcp.srcport"]
                or row["udp.srcport"]
            )

            dst_port = (
                row["tcp.dstport"]
                or row["udp.dstport"]
            )

            blocks.append({
                "block_id": (
                    f"{document_id}-B{frame:06d}"
                ),
                "location": f"Packet:{frame}",
                "kind": "network_packet",
                "content": (
                    f"Packet {frame}: "
                    f"{row['frame.protocols']}"
                ),
                "frame_number": frame,
                "relative_time": row[
                    "frame.time_relative"
                ],
                "frame_length": int(
                    row["frame.len"]
                ),
                "src": src,
                "dst": dst,
                "src_port": src_port,
                "dst_port": dst_port,
                "http_method": row[
                    "http.request.method"
                ],
                "tls_handshake_types": row[
                    "tls.handshake.type"
                ],
                "tls_record_version": row[
                    "tls.record.version"
                ],
                "tls_handshake_version": row[
                    "tls.handshake.version"
                ],
                "tls_ciphersuites": row[
                    "tls.handshake.ciphersuite"
                ],
                "observations": observations,
                "verified": False
            })

        if not blocks:

            warnings.append(
                "Empty capture; manual review required"
            )

        if statistics["http_packets"] > 0:

            warnings.append(
                "HTTP observed; business data sensitivity "
                "and assessment scope require review"
            )

        if statistics["tls_packets"] > 0:

            warnings.append(
                "TLS observed; cryptographic compliance "
                "is not established"
            )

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
            "parser": "TShark",
            "parse_status": status,
            "parse_seconds": round(elapsed, 4),
            "verified": False,
            "warnings": warnings,
            "statistics": statistics,
            "block_count": len(blocks),
            "blocks": blocks
        }

    # ==========================================
    # 3. 调用TShark离线解析
    # ==========================================

    def _run_tshark(self, path):

        command = [
            self.tshark,
            "-n",
            "-r", str(path),
            "-c", str(self.MAX_PACKETS + 1),
            "-T", "fields",
            "-E", "header=y",
            "-E", "separator=/t",
            "-E", "quote=d",
            "-E", "occurrence=a"
        ]

        for field in self.FIELDS:

            command.extend(["-e", field])

        try:

            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.TIMEOUT,
                shell=False
            )

        except subprocess.TimeoutExpired as error:

            raise PcapParseError(
                "TShark parsing timeout"
            ) from error

        if completed.returncode != 0:

            raise PcapParseError(
                "TShark failed: "
                + completed.stderr[:500]
            )

        reader = csv.DictReader(
            io.StringIO(completed.stdout),
            delimiter="\t",
            quotechar='"'
        )

        if reader.fieldnames != self.FIELDS:
            raise PcapParseError(
                "Unexpected TShark output schema"
            )

        rows = list(reader)

        if len(rows) > self.MAX_PACKETS:
            raise PcapParseError(
                "Packet count limit exceeded"
            )

        if any(
            None in row
            or any(value is None for value in row.values())
            for row in rows
        ):
            raise PcapParseError(
                "Malformed TShark output"
            )

        return rows
