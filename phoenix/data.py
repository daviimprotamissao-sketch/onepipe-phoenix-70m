import math
import random
import re
from datasets import load_dataset

DATASETS = {
    "common_corpus": "PleIAs/common_corpus",
    "smollm": "HuggingFaceTB/smollm-corpus",
}
LANGUAGE_ALIASES = {
    "portuguese": "pt", "english": "en", "spanish": "es", "french": "fr",
    "german": "de", "italian": "it", "polish": "pl", "dutch": "nl",
    "arabic": "ar", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "por": "pt", "eng": "en", "spa": "es", "fra": "fr", "fre": "fr",
}
SMOLLM_TEXT_CONFIGS = ("cosmopedia-v2", "fineweb-edu-dedup")
SMOLLM_CONFIGS = {*SMOLLM_TEXT_CONFIGS, "all"}
DEFAULT_CONFIGS = {
    "common_corpus": "default",
    "smollm": "all",
}
DEFAULT_MIX_WEIGHTS = {"common_corpus": 0.7, "smollm": 0.3}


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
    """Stream normalized text from Common Corpus or SmolLM-Corpus."""
    if source not in DATASETS:
        raise ValueError(f"Unknown source {source!r}; choose from {sorted(DATASETS)}")
    config = config or DEFAULT_CONFIGS[source]

    if source == "smollm" and config not in SMOLLM_CONFIGS:
        raise ValueError(
            f"Unsupported SmolLM config {config!r}; use all, cosmopedia-v2, "
            "or fineweb-edu-dedup. python-edu needs a separate SWH content fetch."
        )

    if source == "smollm" and config == "all":
        yielded = 0
        for subconfig in SMOLLM_TEXT_CONFIGS:
            remaining = None if max_documents is None else max_documents - yielded
            if remaining is not None and remaining <= 0:
                break
            for text in iter_texts(
                source="smollm", config=subconfig, split=split,
                languages=languages, max_documents=remaining,
                require_permissive_license=require_permissive_license,
                min_language_score=min_language_score,
            ):
                yield text
                yielded += 1
        return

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


def parse_mix_weights(value=None):
    """Parse document-sampling weights from a mapping or 'source=weight,...'."""
    if value is None:
        weights = dict(DEFAULT_MIX_WEIGHTS)
    elif isinstance(value, dict):
        weights = {str(key): float(weight) for key, weight in value.items()}
    else:
        weights = {}
        for item in str(value).split(","):
            if not item.strip():
                continue
            try:
                source, weight = item.split("=", 1)
                weights[source.strip()] = float(weight.strip())
            except ValueError as exc:
                raise ValueError(
                    "Mix weights must look like common_corpus=0.7,smollm=0.3"
                ) from exc

    if not weights:
        raise ValueError("At least one positive source weight is required")
    unknown = set(weights) - set(DATASETS)
    if unknown:
        raise ValueError(f"Unknown mixture sources: {sorted(unknown)}")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Mixture weights must be finite and non-negative")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one mixture weight must be positive")
    return {source: weight / total for source, weight in weights.items() if weight > 0}


def iter_mixed_texts(
    weights=None,
    configs=None,
    split="train",
    languages=None,
    max_documents=None,
    seed=42,
    require_permissive_license=True,
    min_language_score=0.8,
):
    """Interleave corpus streams by document-level sampling weights."""
    normalized = parse_mix_weights(weights)
    configs = configs or {}
    streams = {
        source: iter(iter_texts(
            source=source,
            config=configs.get(source),
            split=split,
            languages=languages,
            max_documents=None,
            require_permissive_license=require_permissive_license,
            min_language_score=min_language_score,
        ))
        for source in normalized
    }
    rng = random.Random(seed)
    yielded = 0

    while streams and (max_documents is None or yielded < max_documents):
        sources = list(streams)
        source = rng.choices(
            sources,
            weights=[normalized[name] for name in sources],
            k=1,
        )[0]
        try:
            text = next(streams[source])
        except StopIteration:
            del streams[source]
            continue
        yield text
        yielded += 1
