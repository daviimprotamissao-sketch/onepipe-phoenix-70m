import torch
from phoenix.config import PhoenixConfig
from phoenix.model import PhoenixModel


def tiny_config():
    return PhoenixConfig(vocab_size=128, max_seq_len=32, d_model=64,
                         n_layers=2, n_heads=4, ffn_dim=160)


def test_forward_and_loss():
    model = PhoenixModel(tiny_config())
    tokens = torch.randint(0, 128, (2, 16))
    result = model(tokens, labels=tokens)
    assert result["logits"].shape == (2, 16, 128)
    assert result["loss"].ndim == 0
    assert torch.isfinite(result["loss"])


def test_optimizer_step():
    model = PhoenixModel(tiny_config())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, 128, (2, 16))
    loss = model(tokens, labels=tokens)["loss"]
    loss.backward()
    opt.step()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_parameter_count_target():
    model = PhoenixModel(PhoenixConfig())
    count = model.parameter_count()
    assert 65_000_000 <= count <= 75_000_000


def test_rejects_oversized_sequence():
    model = PhoenixModel(tiny_config())
    try:
        model(torch.zeros((1, 33), dtype=torch.long))
        assert False, "expected ValueError"
    except ValueError:
        pass
