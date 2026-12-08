"""Small live-data check for every enabled corpus/config adapter."""
import json
from pathlib import Path

from phoenix.data import iter_texts

CASES = [
    ("common_corpus", "default", None),
    ("oscar", "unshuffled_deduplicated_pt", ["pt"]),
    ("smollm", "cosmopedia-v2", ["en"]),
    ("smollm", "fineweb-edu-dedup", ["en"]),
]


def main():
    report = []
    for source, config, languages in CASES:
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
        json.dumps(report, indent=2) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
