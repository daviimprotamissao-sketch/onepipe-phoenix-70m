import pytest
from phoenix.config import PhoenixConfig
from phoenix.model import PhoenixModel


def test_config_validation_rejects_bad_dropout():
    with pytest.raises(ValueError, match="dropout"):
        PhoenixConfig(dropout=1.0).validate()


def test_large_profile_dimensions_are_valid():
    config = PhoenixConfig(vocab_size=65536, max_seq_len=2048,
                           d_model=2048, n_layers=24, n_heads=16,
                           ffn_dim=5504)
    config.validate()
    model = PhoenixModel(config)
    assert model.parameter_count() > 1_300_000_000
