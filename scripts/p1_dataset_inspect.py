
import json
from pathlib import Path
from huggingface_hub import HfApi

DATASETS = {
    "CPT": "RISys-Lab/RedSage-CFW",
    "SFT": "RISys-Lab/RedSage-Conv",
    "DPO": "allenai/llama-3.1-tulu-3-8b-preference-mixture",
    "Eval": "cseval/cs-eval"
}

api = HfApi()
records = []

for stage, repo_id in DATASETS.items():

    print("\n" + "=" * 60)
    print("Stage:", stage)
    print("Dataset:", repo_id)

    try:
        info = api.dataset_info(
            repo_id=repo_id,
            files_metadata=True
        )

        card = (
            info.card_data.to_dict()
            if info.card_data is not None
            else {}
        )

        files = [
            {
                "name": f.rfilename,
                "size_bytes": f.size
            }
            for f in info.siblings
        ]

        total_size = sum(
            f["size_bytes"] or 0
            for f in files
        )

        record = {
            "stage": stage,
            "dataset": repo_id,
            "revision": info.sha,
            "license": card.get("license"),
            "gated": info.gated,
            "private": info.private,
            "file_count": len(files),
            "total_size_mib": round(
                total_size / 1024**2, 2
            ),
            "files": files,
            "status": "METADATA_OK"
        }

        print("Revision:", info.sha)
        print("License:", record["license"])
        print("Gated:", info.gated)
        print("Files:", len(files))
        print(
            "Total size:",
            record["total_size_mib"],
            "MiB"
        )

    except Exception as e:

        record = {
            "stage": stage,
            "dataset": repo_id,
            "status": "BLOCKED",
            "error": str(e)
        }

        print("Error:", e)

    records.append(record)

Path("results").mkdir(exist_ok=True)

output = Path("results/p1_dataset_manifest.json")

output.write_text(
    json.dumps(
        records,
        ensure_ascii=False,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

print("\nManifest saved:", output)

if all(
    r["status"] == "METADATA_OK"
    for r in records
):
    print("P1-01 Metadata inspection: PASS")
else:
    print("P1-01 Metadata inspection: PARTIAL")
