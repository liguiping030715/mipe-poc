
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

from huggingface_hub import (
    HfApi,
    hf_hub_download
)


# ==========================================
# 1. 审计配置
# ==========================================

ROOT = Path("data/raw/public_audit")

OUTPUT = Path(
    "results/p11_09a_dataset_audit.json"
)

ROOT.mkdir(parents=True, exist_ok=True)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

api = HfApi()

DATASETS = [

    {
        "repo_id": "zjunlp/InstructIE",
        "task": "structured_information_extraction",
        "expected_fields": [
            "id",
            "text",
            "relation"
        ],
        "candidate_use": "SFT"
    },

    {
        "repo_id": "real-jiakai/chinese-squadv2",
        "task": "answerability_and_reading",
        "expected_fields": [
            "id",
            "context",
            "question",
            "answers",
            "is_impossible"
        ],
        "candidate_use": "SFT_DPO"
    },

    {
        "repo_id": "zjunlp/iepile",
        "task": "information_extraction",
        "expected_fields": [],
        "candidate_use": "RESTRICTED"
    }
]


# ==========================================
# 2. 文件指纹
# ==========================================

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# ==========================================
# 3. 授权初筛
#
# 注意：初筛不等于法律授权确认。
# 所有数据默认禁止进入训练。
# ==========================================

def license_review(license_value):

    if isinstance(license_value, list):

        license_text = " ".join(
            str(x) for x in license_value
        ).lower()

    else:

        license_text = str(
            license_value or ""
        ).lower()

    if (
        "-nc" in license_text
        or "noncommercial" in license_text
        or "non-commercial" in license_text
    ):

        return "NONCOMMERCIAL_RESTRICTED"

    if (
        not license_value
        or license_text == "none"
        or license_text == "other"
    ):

        return "LICENSE_UNCLEAR"

    if "-sa" in license_text:

        return "SHAREALIKE_REVIEW_REQUIRED"

    return "MANUAL_REVIEW_REQUIRED"


# ==========================================
# 4. Hugging Face仓库元数据审计
# ==========================================

records = []

for dataset in DATASETS:

    repo_id = dataset["repo_id"]

    print("\n" + "=" * 60)

    print("Dataset:", repo_id)

    try:

        info = api.dataset_info(
            repo_id=repo_id,
            files_metadata=True
        )

        revision = info.sha

        if not revision:

            raise RuntimeError(
                "Missing repository revision"
            )

        # 获取数据卡片元数据

        card = (
            info.card_data.to_dict()

            if info.card_data is not None

            else {}
        )

        license_value = card.get("license")

        review_status = license_review(
            license_value
        )

        # 获取完整文件清单
        # 这里只读取元数据，不下载训练文件

        files = []

        for item in info.siblings or []:

            files.append({

                "filename":
                    item.rfilename,

                "size_bytes":
                    item.size
            })

        # 在固定版本上下载README

        local_readme = None

        readme_hash = None

        if any(

            item["filename"] == "README.md"

            for item in files

        ):

            downloaded = hf_hub_download(

                repo_id=repo_id,

                repo_type="dataset",

                filename="README.md",

                revision=revision
            )

            target = ROOT / (
                repo_id.replace("/", "__")
            )

            target.mkdir(
                parents=True,
                exist_ok=True
            )

            local_readme = (
                target / "README.md"
            )

            local_readme.write_bytes(
                Path(downloaded).read_bytes()
            )

            readme_hash = sha256(
                local_readme
            )

        record = {

            **dataset,

            "revision":
                revision,

            "gated":
                info.gated,

            "private":
                info.private,

            "license_metadata":
                license_value,

            "license_review_status":
                review_status,

            "repository_access":
                "PASS",

            "files":
                files,

            "file_count":
                len(files),

            "readme_path":
                str(local_readme)
                if local_readme
                else None,

            "readme_sha256":
                readme_hash,

            "training_data_downloaded":
                False,

            "training_enabled":
                False,

            "commercial_use_approved":
                False
        }

        records.append(record)

        print("Revision:", revision)

        print("License:", license_value)

        print("Gated:", info.gated)

        print("Files:", len(files))

        print("Review:", review_status)

        print("Training enabled: NO")

        for item in files:

            name = item["filename"]

            if name.lower().endswith(
                (
                    ".json",
                    ".jsonl",
                    ".parquet",
                    ".zip",
                    ".gz"
                )
            ):

                print(
                    "Data file:",
                    name,
                    item["size_bytes"]
                )

    except Exception as exc:

        records.append({

            **dataset,

            "repository_access":
                "FAILED",

            "error_type":
                type(exc).__name__,

            "training_enabled":
                False,

            "commercial_use_approved":
                False
        })

        print(
            "Audit failed:",
            type(exc).__name__
        )


# ==========================================
# 5. 记录非Hugging Face官方数据源
#
# 此部分为公开文档人工初审记录，
# 不是本地文件验证结果。
# ==========================================

external_sources = [

    {
        "dataset": "OCNLI",

        "official_url":
            "https://github.com/CLUEbenchmark/OCNLI",

        "declared_license":
            "CC BY-NC 2.0",

        "task":
            "Chinese natural language inference",

        "review_status":
            "NONCOMMERCIAL_RESTRICTED",

        "local_download_verified":
            False,

        "training_enabled":
            False
    },

    {
        "dataset": "ContractNLI",

        "official_url":
            "https://stanfordnlp.github.io/contract-nli/",

        "declared_license":
            "CC BY 4.0",

        "task":
            "Document NLI and evidence identification",

        "review_status":
            "MANUAL_TERMS_REVIEW_REQUIRED",

        "local_download_verified":
            False,

        "training_enabled":
            False
    }
]


# ==========================================
# 6. 保存审计报告
# ==========================================

accessible = sum(

    item["repository_access"] == "PASS"

    for item in records
)

report = {

    "experiment": "P11-09A",

    "created_at":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "purpose":
        "public_dataset_admission_audit",

    "huggingface_datasets":
        records,

    "external_sources":
        external_sources,

    "huggingface_accessible":
        accessible,

    "huggingface_total":
        len(DATASETS),

    "training_enabled_count":
        0,

    "training_started":
        False,

    "status":
        "AUDIT_COMPLETED"
}

OUTPUT.write_text(

    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)


# ==========================================
# 7. 输出汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-09A")

print(
    "Hugging Face repositories:",
    len(DATASETS)
)

print(
    "Accessible:",
    accessible,
    "/",
    len(DATASETS)
)

print(
    "External sources:",
    len(external_sources)
)

print("Training data downloaded: NO")

print("Training enabled: 0")

print("Training started: NO")

print("Results saved:", OUTPUT)

print("P11-09A: AUDIT_COMPLETED")
