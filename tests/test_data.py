from phoenix.data import allowed_license, normalize_language

def test_license_allowlist():
    assert allowed_license("Public Domain")
    assert allowed_license("CC BY 4.0")
    assert allowed_license("CC0 1.0")
    assert allowed_license("MIT")
    assert not allowed_license("CC BY-SA 4.0")
    assert not allowed_license("CC BY-NC 4.0")
    assert not allowed_license("CC BY-ND 4.0")
    assert not allowed_license("GPL-2.0")
    assert not allowed_license("unknown")
    assert not allowed_license(None)

def test_language_normalization():
    assert normalize_language("Portuguese")=="pt"
    assert normalize_language("por")=="pt"
    assert normalize_language("en-US")=="en"
    assert normalize_language("French")=="fr"
    assert normalize_language(None) is None

def test_dataset_defaults_and_supported_configs():
    from phoenix.data import DEFAULT_CONFIGS, DATASETS, SMOLLM_CONFIGS
    assert set(DATASETS)=={"common_corpus","oscar","smollm"}
    assert DEFAULT_CONFIGS["oscar"]=="unshuffled_deduplicated_pt"
    assert "cosmopedia-v2" in SMOLLM_CONFIGS
    assert "fineweb-edu-dedup" in SMOLLM_CONFIGS
