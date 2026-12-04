
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, get_token

MANIFEST = Path("results/p1_dataset_manifest.json")
ACCESS = Path("results/p1_access_check.json")
OUTPUT = Path("results/p1_schema_inspect.json")

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

access = {
    item["stage"]: item
    for item in json.loads(
        ACCESS.read_text(encoding="utf-8")
    )
}

token = get_token()
assert token, "Hugging Face authentication required"

fs = HfFileSystem(token=token)

records = []

EXPECTED_FIELDS = {
    "CPT": {"id", "text", "metadata"},
    "SFT": {"id", "conversations"},
    "DPO": {"prompt", "chosen", "rejected"},
    "Eval": {"question", "answer"}
}

for dataset in manifest:

    stage = dataset["stage"]
    repo_id = dataset["dataset"]
    revision = dataset["revision"]

    print("\n" + "=" * 60)
    print("Stage:", stage)
    print("Dataset:", repo_id)

    record = {
        "stage": stage,
        "dataset": repo_id,
        "revision": revision,
        "license": dataset["license"]
    }

    try:

        assert access[stage]["status"] == "ACCESS_OK"

        filename = access[stage]["filename"]

        # SFT优先选择安全知识类数据
        if stage == "SFT":

            candidates = [
                f for f in dataset["files"]
                if f["name"].startswith(
                    "cybersecurity_knowledge"
                )
                and f["name"].endswith(".parquet")
                and f.get("size_bytes")
            ]

            if not candidates:
                raise RuntimeError(
                    "No knowledge-oriented SFT file found"
                )

            candidates.sort(
                key=lambda f: f["size_bytes"]
            )

            filename = candidates[0]["name"]

        remote_path = (
            f"datasets/{repo_id}"
            f"@{revision}/{filename}"
        )

        record["filename"] = filename

        print("Selected file:", filename)

        # 不读取完整训练数据
        if filename.endswith(".parquet"):

            with fs.open(
                remote_path,
                "rb",
                block_size=1024 * 1024,
                cache_type="none"
            ) as f:

                parquet = pq.ParquetFile(f)

                schema = parquet.schema_arrow

                record["num_rows"] = (
                    parquet.metadata.num_rows
                )

                record["num_row_groups"] = (
                    parquet.metadata.num_row_groups
                )

                record["fields"] = [
                    {
                        "name": field.name,
                        "type": str(field.type),
                        "nullable": field.nullable
                    }
                    for field in schema
                ]

        elif filename.endswith(".jsonl"):

            # 仅检查第一条记录的字段
            with fs.open(
                remote_path,
                "rb",
                block_size=1024 * 1024
            ) as f:

                row = json.loads(
                    f.readline().decode("utf-8")
                )

                record["fields"] = [
                    {
                        "name": name,
                        "type": type(value).__name__
                    }
                    for name, value in row.items()
                ]

        else:
            raise ValueError("Unsupported file format")

        actual_fields = {
            field["name"]
            for field in record["fields"]
        }

        missing = (
            EXPECTED_FIELDS[stage] - actual_fields
        )

        record["missing_expected_fields"] = sorted(
            missing
        )

        record["status"] = (
            "SCHEMA_OK"
            if not missing
            else "SCHEMA_REVIEW_REQUIRED"
        )

    except Exception as error:

        record["status"] = "BLOCKED"

        # 不输出可能含认证信息的完整请求URL
        record["error_type"] = type(error).__name__

    records.append(record)

    print(json.dumps(
        record,
        ensure_ascii=False,
        indent=2
    ))

OUTPUT.write_text(
    json.dumps(
        records,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Schema results saved:", OUTPUT)

if all(
    r["status"] == "SCHEMA_OK"
    for r in records
):
    print("P1-03 Schema inspection: PASS")
else:
    print("P1-03 Schema inspection: REVIEW REQUIRED")
