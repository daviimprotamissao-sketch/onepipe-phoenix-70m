from phoenix.data import allowed_license, normalize_language


def test_license_allowlist():
    assert allowed_license("Public Domain")
    assert allowed_license("US Federal Public Domain")
    assert allowed_license("CC BY 4.0")
    assert allowed_license("CC-By")
    assert allowed_license("CC0 1.0")
    assert allowed_license("MIT")
    assert allowed_license("Apache-2.0")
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
