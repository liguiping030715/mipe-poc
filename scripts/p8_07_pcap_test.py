
import ssl
import json
import struct
import hashlib
import subprocess

from pathlib import Path

from scapy.all import Ether, IP, TCP, UDP, Raw, wrpcap

from src.pcap_parser import (
    PcapParser,
    PcapParseError
)

PROJECT_ID = "PROJECT-DEMO-001"

ROOT = Path("evidence/demo_pcaps")
ROOT.mkdir(parents=True, exist_ok=True)

# ==============================================
# 1. 构造模拟HTTP通信
# 使用文档示例地址，不发送实际网络数据包
# ==============================================

client = "192.0.2.10"
server = "192.0.2.20"

http_request = (
    b"GET /demo HTTP/1.1\r\n"
    b"Host: example.invalid\r\n"
    b"Connection: close\r\n\r\n"
)

http_response = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Length: 4\r\n"
    b"Connection: close\r\n\r\n"
    b"DEMO"
)

eth_out = Ether(
    src="02:00:00:00:00:01",
    dst="02:00:00:00:00:02"
)

eth_in = Ether(
    src="02:00:00:00:00:02",
    dst="02:00:00:00:00:01"
)

http_packets = [
    eth_out
    / IP(src=client, dst=server)
    / TCP(
        sport=51000,
        dport=80,
        flags="PA",
        seq=1,
        ack=1
    )
    / Raw(load=http_request),

    eth_in
    / IP(src=server, dst=client)
    / TCP(
        sport=80,
        dport=51000,
        flags="PA",
        seq=1,
        ack=1 + len(http_request)
    )
    / Raw(load=http_response)
]

http_path = ROOT / "http_demo.pcap"

wrpcap(str(http_path), http_packets)

print("HTTP fixture created")

# ==============================================
# 2. 在内存中生成真实TLS ClientHello
# 不建立网络连接
# ==============================================

context = ssl.create_default_context()

incoming = ssl.MemoryBIO()
outgoing = ssl.MemoryBIO()

connection = context.wrap_bio(
    incoming,
    outgoing,
    server_side=False,
    server_hostname="example.invalid"
)

try:

    connection.do_handshake()

except ssl.SSLWantReadError:

    pass

client_hello = outgoing.read()

assert client_hello
assert client_hello[0] == 22

tls_packet = (
    eth_out
    / IP(src=client, dst=server)
    / TCP(
        sport=52000,
        dport=443,
        flags="PA",
        seq=1,
        ack=1
    )
    / Raw(load=client_hello)
)

tls_path = ROOT / "tls_demo.pcap"

wrpcap(str(tls_path), [tls_packet])

print("TLS fixture created")

# ==============================================
# 3. 构造混合协议抓包文件
# ==============================================

udp_packet = (
    eth_out
    / IP(src=client, dst=server)
    / UDP(
        sport=53000,
        dport=9999
    )
    / Raw(load=b"synthetic UDP data")
)

mixed_path = ROOT / "mixed_demo.pcap"

wrpcap(
    str(mixed_path),
    http_packets + [tls_packet, udp_packet]
)

# ==============================================
# 4. 创建有效的空PCAP文件
# ==============================================

empty_path = ROOT / "empty.pcap"

empty_path.write_bytes(
    struct.pack(
        "<IHHIIII",
        0xa1b2c3d4,
        2,
        4,
        0,
        0,
        65535,
        1
    )
)

# ==============================================
# 5. 执行真实TShark解析
# ==============================================

parser = PcapParser()

http = parser.parse(
    http_path,
    PROJECT_ID,
    "PCAP-001"
)

tls = parser.parse(
    tls_path,
    PROJECT_ID,
    "PCAP-002"
)

mixed = parser.parse(
    mixed_path,
    PROJECT_ID,
    "PCAP-003"
)

empty = parser.parse(
    empty_path,
    PROJECT_ID,
    "PCAP-EMPTY"
)

documents = [http, tls, mixed]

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


# ==============================================
# 6. 正常协议解析验证
# ==============================================

check(
    "T01 HTTP packet count",
    http["statistics"]["total_packets"] == 2
)

check(
    "T02 HTTP protocol recognition",
    http["statistics"]["http_packets"] == 2
)

check(
    "T03 HTTP method recognition",
    any(
        block["http_method"] == "GET"
        for block in http["blocks"]
    )
)

check(
    "T04 TLS protocol recognition",
    tls["statistics"]["tls_packets"] == 1
)

check(
    "T05 TLS ClientHello recognition",
    tls["statistics"]["tls_client_hello"] == 1
)

check(
    "T06 No false ServerHello",
    tls["statistics"]["tls_server_hello"] == 0
)

check(
    "T07 TLS ciphersuite field extraction",
    any(
        block["tls_ciphersuites"]
        for block in tls["blocks"]
    )
)

check(
    "T08 Mixed protocol recognition",
    mixed["statistics"]["total_packets"] == 4
    and mixed["statistics"]["http_packets"] == 2
    and mixed["statistics"]["tls_packets"] == 1
    and mixed["statistics"]["udp_packets"] == 1
)

# ==============================================
# 7. 证据归属及来源验证
# ==============================================

check(
    "T09 Packet attribution",
    all(
        block["location"]
        == f"Packet:{block['frame_number']}"

        for doc in documents
        for block in doc["blocks"]
    )
)

check(
    "T10 File fingerprint verification",
    all(
        doc["sha256"]
        == hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        for doc, path in zip(
            documents,
            [http_path, tls_path, mixed_path]
        )
    )
)

check(
    "T11 Evidence remains unverified",
    all(
        doc["verified"] is False
        and all(
            block["verified"] is False
            for block in doc["blocks"]
        )
        for doc in documents
    )
)

check(
    "T12 Empty capture requires review",
    empty["parse_status"] == "REVIEW_REQUIRED"
)

# ==============================================
# 8. 异常文件测试
# ==============================================

bad_path = ROOT / "invalid.pcap"
bad_path.write_bytes(b"not a valid pcap")

rejected = False

try:

    parser.parse(
        bad_path,
        PROJECT_ID,
        "PCAP-INVALID"
    )

except PcapParseError:

    rejected = True

check(
    "T13 Invalid capture rejection",
    rejected
)

fake_path = ROOT / "fake.pcapng"

fake_path.write_bytes(
    http_path.read_bytes()
)

rejected = False

try:

    parser.parse(
        fake_path,
        PROJECT_ID,
        "PCAP-FAKE"
    )

except PcapParseError:

    rejected = True

check(
    "T14 Format mismatch rejection",
    rejected
)

# ==============================================
# 9. 不允许自动得出密码合规结论
# ==============================================

check(
    "T15 No automatic compliance verdict",
    all(
        doc["verified"] is False
        and "compliance_status" not in doc
        for doc in documents
    )
)

# ==============================================
# 10. 保存真实解析结果
# ==============================================

Path("results").mkdir(exist_ok=True)

Path(
    "results/p8_07_parsed_pcaps.json"
).write_text(
    json.dumps(
        documents,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

tshark_version = subprocess.check_output(
    ["tshark", "--version"],
    text=True
).splitlines()[0]

result = {
    "experiment": "P8-07",
    "mode": "synthetic_capture_test",
    "parser": "TShark",
    "tshark_version": tshark_version,
    "documents": len(documents),
    "total_parsed_packets": sum(
        doc["block_count"]
        for doc in documents
    ),
    "verified_documents": 0,
    "tests": records,
    "total_tests": len(records),
    "passed_tests": sum(
        row["passed"]
        for row in records
    ),
    "status": "PASS"
}

Path(
    "results/p8_07_pcap_test.json"
).write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)

for doc in documents:

    print("\nFile:", doc["filename"])

    print(
        json.dumps(
            doc["statistics"],
            indent=2
        )
    )

print("\nDocuments:", len(documents))
print(
    "Total parsed packets:",
    result["total_parsed_packets"]
)
print("Verified documents: 0")

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("P8-07 PCAP parsing: PASS")
