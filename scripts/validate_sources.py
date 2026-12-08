"""Live-data check for each corpus adapter; OSCAR requires an accepted HF gate."""
import json
import os
from pathlib import Path

from phoenix.data import iter_texts

CASES = [
    ("common_corpus", "default", None),
    ("smollm", "cosmopedia-v2", ["en"]),
    ("smollm", "fineweb-edu-dedup", ["en"]),
    ("oscar", "unshuffled_deduplicated_pt", ["pt"]),
]


def main():
    report = []
    for source, config, languages in CASES:
        if source == "oscar" and not os.environ.get("HF_TOKEN"):
            item = {
                "source": source,
                "config": config,
                "status": "requires_hf_token",
                "detail": "OSCAR is gated on Hugging Face; accept its conditions and set the HF_TOKEN Actions secret.",
            }
            report.append(item)
            print("WARNING: " + json.dumps(item))
            continue

        sample = next(iter_texts(
            source=source,
            config=config,
            languages=languages,
            max_documents=1,
        ), None)
        if not sample:
            raise RuntimeError(
                f"No usable text returned by {source}/{config}; "
                "check the dataset config, schema, filters, and access."
            )
        item = {
            "source": source,
            "config": config,
            "sample_characters": len(sample),
            "status": "ok",
        }
        report.append(item)
        print(json.dumps(item))

    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/source-validation.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
