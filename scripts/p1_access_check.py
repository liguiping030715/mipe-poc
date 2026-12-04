
import json
from pathlib import Path

import requests
from huggingface_hub import get_token, hf_hub_url

MANIFEST = Path("results/p1_dataset_manifest.json")
OUTPUT = Path("results/p1_access_check.json")

# 1. 读取数据集清单
datasets = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

# 2. 自动读取本地认证缓存
token = get_token()

assert token is not None, "请先执行 hf auth login"

print("Hugging Face authentication: OK")

records = []

# 3. 逐个检查数据集
for dataset in datasets:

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
        "license": dataset["license"],
        "gated": dataset["gated"]
    }

    # 4. 选择真实数据文件，而不是README
    candidates = [
        f for f in dataset["files"]
        if f["name"].endswith(
            (
                ".parquet",
                ".jsonl",
                ".json",
                ".csv",
                ".jsonl.gz",
                ".arrow"
            )
        )
        and f.get("size_bytes", 0)
        and not f["name"].endswith(
            ("dataset_info.json", "config.json")
        )
    ]

    if not candidates:
        record["status"] = "NO_DATA_FILE"
        records.append(record)
        print("No supported data file")
        continue

    # 优先选择Parquet文件
    candidates.sort(
        key=lambda f: (
            not f["name"].endswith(".parquet"),
            f["size_bytes"]
        )
    )

    selected = candidates[0]
    filename = selected["name"]

    record["filename"] = filename
    record["file_size_mib"] = round(
        selected["size_bytes"] / 1024**2, 2
    )

    print("Selected file:", filename)
    print("File size:", record["file_size_mib"], "MiB")

    url = hf_hub_url(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        revision=revision
    )

    headers = {
        "Authorization": f"Bearer {token}",
        "Range": "bytes=0-63",
        "Accept-Encoding": "identity"
    }

    try:

        # 5. 只读取文件头，不下载完整文件
        with requests.get(
            url,
            headers=headers,
            stream=True,
            timeout=(15, 60)
        ) as response:

            record["http_status"] = response.status_code

            if response.status_code in (200, 206):

                sample = response.raw.read(64)

                record["bytes_read"] = len(sample)

                if filename.endswith(".parquet"):
                    valid = sample.startswith(b"PAR1")
                else:
                    valid = (
                        len(sample) > 0
                        and "text/html" not in
                        response.headers.get(
                            "Content-Type", ""
                        ).lower()
                    )

                record["status"] = (
                    "ACCESS_OK"
                    if valid
                    else "INVALID_FILE_HEADER"
                )

            elif response.status_code in (401, 403):

                record["status"] = "ACCESS_DENIED"

            else:

                record["status"] = "HTTP_ERROR"

    except requests.RequestException as error:

        record["status"] = "NETWORK_ERROR"
        record["error_type"] = type(error).__name__

    records.append(record)

    print(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2
        )
    )

# 6. 保存检查结果
OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT.write_text(
    json.dumps(
        records,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

passed = sum(
    r["status"] == "ACCESS_OK"
    for r in records
)

print("\n" + "=" * 60)
print(f"Accessible datasets: {passed}/{len(records)}")
print("Results saved:", OUTPUT)

if passed == len(datasets):
    print("P1-02 Access check: PASS")
else:
    print("P1-02 Access check: PARTIAL")
