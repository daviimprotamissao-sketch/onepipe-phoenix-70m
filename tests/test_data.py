import pytest

from phoenix.data import allowed_license, normalize_language


def test_license_allowlist():
    assert allowed_license("Public Domain")
    assert allowed_license("US Federal Public Domain")
    assert allowed_license("CC BY 4.0")
    assert allowed_license("CC0 1.0")
    assert allowed_license("MIT")
    assert allowed_license("Apache License, Version 2.0")
    assert not allowed_license("CC BY-SA 4.0")
    assert not allowed_license("CC BY-NC 4.0")
    assert not allowed_license("CC BY-ND 4.0")
    assert not allowed_license("GPL-2.0")
    assert not allowed_license("unknown")
    assert not allowed_license(None)


def test_language_normalization():
    assert normalize_language("Portuguese") == "pt"
    assert normalize_language("por") == "pt"
    assert normalize_language("en-US") == "en"
    assert normalize_language("French") == "fr"
    assert normalize_language(None) is None


def test_dataset_defaults_and_supported_configs():
    from phoenix.data import DEFAULT_CONFIGS, DATASETS, SMOLLM_CONFIGS

    assert set(DATASETS) == {"common_corpus", "smollm"}
    assert set(DEFAULT_CONFIGS) == {"common_corpus", "smollm"}
    assert SMOLLM_CONFIGS == {"all", "cosmopedia-v2", "fineweb-edu-dedup"}
    assert DEFAULT_CONFIGS["smollm"] == "all"


def test_common_corpus_adapter_filters_license_and_normalizes_language(monkeypatch):
    import phoenix.data as data

    rows = [
        {"text": "A" * 60, "license": "CC BY 4.0", "language": "Portuguese"},
        {"text": "B" * 60, "license": "CC BY-SA 4.0", "language": "pt"},
        {"text": "C" * 60, "license": "CC BY 4.0", "language": "en"},
    ]
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: iter(rows))
    assert list(data.iter_texts(source="common_corpus", languages=["Portuguese"])) == ["A" * 60]


def test_smollm_cosmopedia_adapter(monkeypatch):
    import phoenix.data as data

    rows = [{"text": "Educational explanation. " * 4}]
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: iter(rows))
    assert list(data.iter_texts(source="smollm", config="cosmopedia-v2", languages=["en"])) == [rows[0]["text"].strip()]


def test_smollm_fineweb_edu_metadata_filter(monkeypatch):
    import phoenix.data as data

    rows = [
        {"text": "High confidence English text. " * 3, "metadata": {"language": "en", "language_score": 0.99}},
        {"text": "Low confidence English text. " * 3, "metadata": {"language": "en", "language_score": 0.2}},
        {"text": "Invalid score text. " * 3, "metadata": {"language": "en", "language_score": "n/a"}},
    ]
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: iter(rows))
    assert list(data.iter_texts(source="smollm", config="fineweb-edu-dedup", languages=["English"])) == [rows[0]["text"].strip()]


def test_unsupported_smollm_python_edu_is_explicit(monkeypatch):
    import phoenix.data as data

    with pytest.raises(ValueError, match="SWH content fetch"):
        list(data.iter_texts(source="smollm", config="python-edu"))


def test_parse_mix_weights_normalizes_and_validates():
    from phoenix.data import parse_mix_weights

    assert parse_mix_weights("common_corpus=2,smollm=2") == {
        "common_corpus": 0.5,
        "smollm": 0.5,
    }
    with pytest.raises(ValueError, match="Unknown mixture sources"):
        parse_mix_weights("not_a_source=1")
    with pytest.raises(ValueError, match="positive"):
        parse_mix_weights("common_corpus=0")
    with pytest.raises(ValueError, match="finite"):
        parse_mix_weights("common_corpus=nan")


def test_iter_mixed_texts_uses_each_weighted_source(monkeypatch):
    import phoenix.data as data

    def fake_iter_texts(source, **kwargs):
        for index in range(5):
            yield f"{source} example {index} " + ("x" * 60)

    monkeypatch.setattr(data, "iter_texts", fake_iter_texts)
    samples = list(data.iter_mixed_texts(
        weights={"common_corpus": 0.5, "smollm": 0.5},
        max_documents=8,
        seed=7,
    ))
    assert len(samples) == 8
    assert any(sample.startswith("common_corpus") for sample in samples)
    assert any(sample.startswith("smollm") for sample in samples)



def test_smollm_all_streams_both_text_configs(monkeypatch):
    import phoenix.data as data

    seen = []

    def fake_load_dataset(dataset, config, **kwargs):
        seen.append(config)
        row = {"text": f"{config} educational content " * 4}
        if config == "fineweb-edu-dedup":
            row["metadata"] = {"language": "en", "language_score": 0.99}
        return iter([row])

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    samples = list(data.iter_texts(source="smollm", config="all"))
    assert len(samples) == 2
    assert seen == ["cosmopedia-v2", "fineweb-edu-dedup"]
