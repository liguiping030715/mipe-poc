
import json
import sqlite3

from pathlib import Path
from copy import deepcopy
from contextlib import closing

from src.knowledge_store import KnowledgeStore

base = json.loads(
    Path("knowledge_base/demo_knowledge.json")
    .read_text(encoding="utf-8")
)

templates = [
    (
        "002",
        "网络和通信安全",
        "通信数据传输保密性核查",
        "network",
        ["通信协议配置", "网络抓包记录", "密码套件核查记录"],
        "检查通信链路是否存在敏感数据明文传输。",
        "核查传输加密机制及密码协议配置。"
    ),
    (
        "003",
        "设备和计算安全",
        "设备用户身份鉴别核查",
        "server",
        ["登录认证配置", "数字证书记录", "身份鉴别测试记录"],
        "核查设备登录过程中用户身份验证机制。",
        "完善设备用户身份鉴别机制。"
    ),
    (
        "004",
        "应用和数据安全",
        "重要数据完整性保护核查",
        "application",
        ["数字签名配置", "完整性校验记录", "数据篡改测试记录"],
        "核查重要业务数据是否具有密码完整性保护机制。",
        "检查数字签名或其他适用的密码完整性保护机制。"
    ),
    (
        "005",
        "物理和环境安全",
        "门禁系统身份鉴别核查",
        "access_control",
        ["门禁设备配置", "人员认证记录", "门禁测试记录"],
        "核查机房出入口的人员身份鉴别机制。",
        "核查门禁身份鉴别中的密码技术应用。"
    ),
    (
        "006",
        "管理制度",
        "密码密钥管理制度核查",
        "management",
        ["密钥管理制度", "密钥生命周期记录", "制度审批记录"],
        "核查密钥生成、存储、分发、更新及销毁相关制度。",
        "完善密钥全生命周期管理制度。"
    )
]

units = [base]

for code, domain, name, obj, evidence, desc, fix in templates:

    item = deepcopy(base)

    item["knowledge_id"] = f"MIPE-DEMO-{code}"

    item["assessment_item"] = {
        "domain": domain,
        "name": name,
        "object_type": obj
    }

    item["evidence_types"] = [
        {
            "evidence_id": f"E{i:02d}",
            "type": text,
            "required": True
        }
        for i, text in enumerate(evidence, 1)
    ]

    item["defect_description"] = desc
    item["remediation"] = [fix]

    # 仅供检索实验使用的占位规则
    item["applicability"] = {
        "field": "demo_applicable",
        "operator": "eq",
        "value": True
    }

    item["decision_rule"]["conditions"] = [
        {
            "field": "demo_condition_verified",
            "operator": "eq",
            "value": True
        }
    ]

    item["provenance"] = {
        "source_type": "synthetic_demo",
        "review_status": "pending",
        "production_enabled": False
    }

    units.append(item)

# 将知识单元持久化，便于后续审计
output = Path("knowledge_base/demo_units.json")

output.write_text(
    json.dumps(
        units,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

with closing(
    sqlite3.connect(
        "knowledge_base/mipe_knowledge.db"
    )
) as conn:

    store = KnowledgeStore(conn)

    for item in units:

        status = store.insert(item)

        print(
            item["knowledge_id"],
            item["assessment_item"]["name"],
            status
        )

    print("\nKnowledge units:", store.count())

    for item in units:
        retrieved = store.get(
            item["knowledge_id"],
            item["version"]
        )

        assert retrieved == item

print("Retrieval demo corpus: PASS")
