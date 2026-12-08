import pytest
from phoenix.config import PhoenixConfig


def test_config_validation_rejects_bad_dropout():
    with pytest.raises(ValueError, match="dropout"):
        PhoenixConfig(dropout=1.0).validate()


def test_large_profiles_are_valid_and_scale_up():
    small = PhoenixConfig()
    large = PhoenixConfig(vocab_size=65536, max_seq_len=2048,
                          d_model=2048, n_layers=24, n_heads=16,
                          ffn_dim=5504)
    larger = PhoenixConfig(vocab_size=65536, max_seq_len=2048,
                           d_model=2560, n_layers=32, n_heads=20,
                           ffn_dim=6912)
    for config in (small, large, larger):
        config.validate()
    assert 1_300_000_000 < large.estimated_parameters() < 1_400_000_000
    assert larger.estimated_parameters() > large.estimated_parameters()
