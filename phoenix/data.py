import re
from datasets import load_dataset

DATASETS = {
    "common_corpus": "PleIAs/common_corpus",
    "oscar": "oscar-corpus/oscar",
    "smollm": "HuggingFaceTB/smollm-corpus",
}
LANGUAGE_ALIASES = {
    "portuguese": "pt", "english": "en", "spanish": "es", "french": "fr",
    "german": "de", "italian": "it", "polish": "pl", "dutch": "nl",
    "arabic": "ar", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "por": "pt", "eng": "en", "spa": "es", "fra": "fr", "fre": "fr",
}
SMOLLM_CONFIGS = {"cosmopedia-v2", "fineweb-edu-dedup"}
DEFAULT_CONFIGS = {
    "common_corpus": "default",
    "oscar": "unshuffled_deduplicated_pt",
    "smollm": "cosmopedia-v2",
}


def allowed_license(value):
    """Conservative allowlist for per-document Common Corpus licenses."""
    if not value:
        return False
    label = str(value).strip().lower()
    normalized = re.sub(r"[^a-z0-9.]+", "-", label).strip("-")
    if re.search(r"(^|-)(nc|nd|sa|gpl)(-|$)", normalized):
        return False
    if "public domain" in label or "public-domain" in normalized:
        return True
    if re.fullmatch(r"cc0(?:-[0-9.]+)?", normalized):
        return True
    if re.fullmatch(r"cc-by(?:-[0-9.]+)?", normalized):
        return True
    return normalized in {
        "mit", "mit-license", "apache-2.0",
        "apache-license-2.0", "apache-license-version-2.0",
    }


def normalize_language(value):
    lang = str(value or "").strip().lower()
    if not lang:
        return None
    if lang in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[lang]
    short = lang.split("-")[0].split("_")[0]
    return short if len(short) in (2, 3) else None


def iter_texts(
    source="common_corpus",
    config=None,
    split="train",
    languages=None,
    max_documents=None,
    require_permissive_license=True,
    min_language_score=0.8,
):
    """Stream normalized text from Common Corpus, OSCAR, or SmolLM."""
    if source not in DATASETS:
        raise ValueError(f"Unknown source {source!r}; choose from {sorted(DATASETS)}")
    config = config or DEFAULT_CONFIGS[source]
    if source == "smollm" and config not in SMOLLM_CONFIGS:
        raise ValueError(
            f"Unsupported SmolLM config {config!r}; use cosmopedia-v2 or "
            "fineweb-edu-dedup; python-edu needs a separate SWH content fetch."
        )
    if source == "oscar" and not config.startswith("unshuffled_deduplicated_"):
        raise ValueError(
            "OSCAR config must be a deduplicated language config, "
            "e.g. unshuffled_deduplicated_pt."
        )

    stream = load_dataset(DATASETS[source], config, split=split, streaming=True)
    allowed = {normalize_language(lang) for lang in languages} if languages else None
    yielded = 0

    for row in stream:
        text = row.get("text")
        if not isinstance(text, str) or len(text.strip()) < 40:
            continue

        if source == "common_corpus":
            if require_permissive_license and not allowed_license(row.get("license")):
                continue
            lang = normalize_language(row.get("language"))
        elif source == "oscar":
            lang = config.rsplit("_", 1)[-1]
        elif config == "fineweb-edu-dedup":
            metadata = row.get("metadata") or {}
            try:
                score = float(metadata.get("language_score", 0.0))
            except (TypeError, ValueError):
                continue
            if score < min_language_score:
                continue
            lang = normalize_language(metadata.get("language"))
        else:
            lang = "en"

        if allowed and (not lang or lang not in allowed):
            continue

        yield text.strip()
        yielded += 1
        if max_documents is not None and yielded >= max_documents:
            break
