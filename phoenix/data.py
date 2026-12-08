import re
from datasets import load_dataset


DATASET_ID = "PleIAs/common_corpus"
# Keep the corpus multilingual by default. A language allowlist can be supplied
# explicitly by callers that need a narrower training subset.
DEFAULT_LANGUAGES = None
LANGUAGE_ALIASES = {
    "portuguese": "pt", "english": "en", "spanish": "es", "french": "fr",
    "german": "de", "italian": "it", "polish": "pl", "dutch": "nl",
    "arabic": "ar", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "por": "pt", "eng": "en", "spa": "es", "fra": "fr", "fre": "fr",
}


def allowed_license(value):
    if not value:
        return False
    label = re.sub(r"\\s+", " ", str(value).strip().lower())
    compact = label.replace(" ", "-")
    if re.search(r"(^|[-_ ])(nc|nd)([-_ .]|$)", compact):
        return False
    return (
        "public domain" in label
        or "cc0" in compact
        or "cc-by" in compact
        or "creative commons attribution" in label
        or label in {"mit", "mit license", "apache-2.0", "apache license 2.0"}
    )


def normalize_language(value):
    lang = str(value or "").strip().lower()
    if not lang:
        return None
    if lang in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[lang]
    short = lang.split("-")[0].split("_")[0]
    return short if len(short) in (2, 3) else None


def iter_texts(dataset_id=DATASET_ID, split="train", languages=DEFAULT_LANGUAGES,
               max_documents=None, require_permissive_license=True):
    """Stream licensed text; preserve all languages unless a filter is supplied."""
    stream = load_dataset(dataset_id, split=split, streaming=True)
    allowed = {str(x).lower() for x in languages} if languages else None
    yielded = 0
    for row in stream:
        text = row.get("text")
        if not isinstance(text, str) or len(text.strip()) < 40:
            continue
        if require_permissive_license and not allowed_license(row.get("license")):
            continue
        lang = normalize_language(row.get("language"))
        if allowed and lang and lang not in allowed:
            continue
        if allowed and not lang:
            continue
        yield text.strip()
        yielded += 1
        if max_documents is not None and yielded >= max_documents:
            break
