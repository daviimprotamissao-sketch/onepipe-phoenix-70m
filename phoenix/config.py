from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class PhoenixConfig:
    # Small defaults are reserved for unit tests and cheap CI smoke runs.
    vocab_size: int = 32000
    max_seq_len: int = 512
    d_model: int = 640
    n_layers: int = 10
    n_heads: int = 10
    ffn_dim: int = 1728
    dropout: float = 0.0
    rope_theta: float = 10000.0

    def validate(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model // self.n_heads % 2:
            raise ValueError("head dimension must be even for RoPE")
        if min(self.vocab_size, self.max_seq_len, self.d_model, self.n_layers,
               self.n_heads, self.ffn_dim) <= 0:
            raise ValueError("Model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def estimated_parameters(self):
        # Tied token embedding / LM head, matching PhoenixModel's parameterization.
        d = self.d_model
        return self.vocab_size * d + self.n_layers * (
            4 * d * d + 3 * d * self.ffn_dim + 2 * d
        ) + d

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        config = cls(**json.loads(Path(path).read_text()))
        config.validate()
        return config
