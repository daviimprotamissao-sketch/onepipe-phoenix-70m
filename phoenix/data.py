import re
from datasets import load_dataset


DATASET_ID = "PleIAs/common_corpus"
DEFAULT_LANGUAGES = ("pt", "en", "es", "fr")


def allowed_license(value):
    if not value:
        return False
    label = re.sub(r"\\s+", " ", str(value).strip().lower())
    if any(term in label for term in ("non-commercial", "noncommercial", " nc", "no derivatives", "no-derivatives", " nd")):
        return False
    return (
        "public domain" in label
        or "cc0" in label
        or "cc-by" in label
        or "creative commons attribution" in label
        or label in {"mit", "mit license", "apache-2.0", "apache license 2.0"}
    )


def iter_texts(dataset_id=DATASET_ID, split="train", languages=DEFAULT_LANGUAGES,
               max_documents=None, require_permissive_license=True):
    """Stream documents; retain only rows with text and, by default, an explicit permissive license."""
    stream = load_dataset(dataset_id, split=split, streaming=True)
    allowed = {str(x).lower() for x in languages} if languages else None
    yielded = 0
    for row in stream:
        text = row.get("text")
        if not isinstance(text, str) or len(text.strip()) < 40:
            continue
        if require_permissive_license and not allowed_license(row.get("license")):
            continue
        lang = str(row.get("language") or "").strip().lower()
        if allowed and lang:
            short = lang.split("-")[0].split("_")[0]
            if short not in allowed and not any(lang.startswith(x) for x in allowed):
                continue
        yield text.strip()
        yielded += 1
        if max_documents is not None and yielded >= max_documents:
            break
