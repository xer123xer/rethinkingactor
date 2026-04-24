from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from rethinking.config import SaeConfig


class BaseSae(ABC):
    input_dim: int
    latent_dim: int

    @abstractmethod
    def encode(self, hidden: list[float]) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, latent: list[float]) -> list[float]:
        raise NotImplementedError


class IdentitySae(BaseSae):
    def __init__(self, input_dim: int, latent_dim: int | None = None) -> None:
        latent_dim = latent_dim if latent_dim is not None else input_dim
        if latent_dim != input_dim:
            raise ValueError("Identity SAE requires latent_dim == input_dim")
        self.input_dim = input_dim
        self.latent_dim = latent_dim

    def encode(self, hidden: list[float]) -> list[float]:
        if len(hidden) != self.input_dim:
            raise ValueError("Hidden vector does not match Identity SAE input_dim")
        return list(hidden)

    def decode(self, latent: list[float]) -> list[float]:
        if len(latent) != self.latent_dim:
            raise ValueError("Latent vector does not match Identity SAE latent_dim")
        return list(latent)


class LinearJsonSae(BaseSae):
    def __init__(
        self,
        encoder: list[list[float]],
        decoder: list[list[float]],
        encoder_bias: list[float] | None = None,
        decoder_bias: list[float] | None = None,
        activation: str = "relu",
    ) -> None:
        self.encoder = encoder
        self.decoder = decoder
        self.encoder_bias = encoder_bias or [0.0 for _ in range(len(encoder[0]))]
        self.decoder_bias = decoder_bias or [0.0 for _ in range(len(decoder[0]))]
        self.activation = activation
        self.input_dim = len(encoder)
        self.latent_dim = len(encoder[0])
        if len(decoder) != self.latent_dim:
            raise ValueError("Decoder latent dimension does not match encoder latent dimension")

    def _activate(self, value: float) -> float:
        if self.activation == "relu":
            return value if value > 0.0 else 0.0
        if self.activation == "identity":
            return value
        raise ValueError(f"Unsupported SAE activation: {self.activation}")

    def encode(self, hidden: list[float]) -> list[float]:
        if len(hidden) != self.input_dim:
            raise ValueError("Hidden vector length does not match SAE input_dim")
        latent: list[float] = []
        for latent_index in range(self.latent_dim):
            total = self.encoder_bias[latent_index]
            for hidden_index, hidden_value in enumerate(hidden):
                total += hidden_value * self.encoder[hidden_index][latent_index]
            latent.append(self._activate(total))
        return latent

    def decode(self, latent: list[float]) -> list[float]:
        if len(latent) != self.latent_dim:
            raise ValueError("Latent vector length does not match SAE latent_dim")
        hidden = list(self.decoder_bias)
        for latent_index, latent_value in enumerate(latent):
            for hidden_index, weight in enumerate(self.decoder[latent_index]):
                hidden[hidden_index] += latent_value * weight
        return hidden



class GemmaScopeSae(BaseSae):
    """JumpReLU SAE adapter for GemmaScope checkpoints.

    Loads from a .npz file (or .safetensors) containing:
      W_enc  [d_model, d_sae]
      b_enc  [d_sae]
      W_dec  [d_sae, d_model]
      b_dec  [d_model]
      threshold  [d_sae]

    Encoding: pre_act = x @ W_enc + b_enc
              latent  = pre_act * (pre_act > threshold)   # JumpReLU
    Decoding: x_hat   = latent @ W_dec + b_dec
    """

    def __init__(self, path: str) -> None:
        arrays = self._load(path)
        self._W_enc = arrays["W_enc"]       # [d_model, d_sae]
        self._b_enc = arrays["b_enc"]       # [d_sae]
        self._W_dec = arrays["W_dec"]       # [d_sae, d_model]
        self._b_dec = arrays["b_dec"]       # [d_model]
        self._threshold = arrays["threshold"]  # [d_sae]
        self.input_dim = int(self._W_enc.shape[0])
        self.latent_dim = int(self._W_enc.shape[1])

    @staticmethod
    def _load(path: str) -> dict[str, Any]:
        p = Path(path)
        if p.suffix == ".npz":
            try:
                import numpy as np
            except ImportError as exc:
                raise RuntimeError("numpy is required to load GemmaScope .npz files") from exc
            data = np.load(str(p))
            return {k: data[k].astype("float32") for k in data.files}
        # safetensors branch (handles .safetensors)
        try:
            import numpy as np
            from safetensors.numpy import load_file
        except ImportError as exc:
            raise RuntimeError(
                "safetensors is required for .safetensors GemmaScope files: pip install safetensors"
            ) from exc
        raw = load_file(str(p))
        return {k: v.astype("float32") for k, v in raw.items()}

    def encode(self, hidden: list[float]) -> list[float]:
        import numpy as np
        x = np.array(hidden, dtype="float32")
        pre_act = x @ self._W_enc + self._b_enc
        latent = pre_act * (pre_act > self._threshold)
        return latent.tolist()

    def decode(self, latent: list[float]) -> list[float]:
        import numpy as np
        z = np.array(latent, dtype="float32")
        return (z @ self._W_dec + self._b_dec).tolist()


class SaeLensSae(BaseSae):
    """SAELens standard-relu SAE adapter.

    Loads from a directory containing:
      sae_weights.safetensors  — keys: W_enc [d_in, d_sae], b_enc [d_sae],
                                        W_dec [d_sae, d_in], b_dec [d_in]
      cfg.json                 — (optional) metadata

    Encoding: latent = relu(x @ W_enc + b_enc)
    Decoding: x_hat  = latent @ W_dec + b_dec
    """

    def __init__(self, path: str) -> None:
        """path may be a directory (containing sae_weights.safetensors) or the .safetensors file."""
        from pathlib import Path as _Path

        p = _Path(path)
        weights_path = p / "sae_weights.safetensors" if p.is_dir() else p
        try:
            import numpy as np
            from safetensors.numpy import load_file
        except ImportError as exc:
            raise RuntimeError(
                "safetensors is required for SaeLensSae: pip install safetensors"
            ) from exc
        raw = load_file(str(weights_path))
        self._W_enc = raw["W_enc"].astype("float32")   # [d_in, d_sae]
        self._b_enc = raw["b_enc"].astype("float32")   # [d_sae]
        self._W_dec = raw["W_dec"].astype("float32")   # [d_sae, d_in]
        self._b_dec = raw["b_dec"].astype("float32")   # [d_in]
        self.input_dim = int(self._W_enc.shape[0])
        self.latent_dim = int(self._W_enc.shape[1])

    def encode(self, hidden: list[float]) -> list[float]:
        import numpy as np
        x = np.array(hidden, dtype="float32")
        pre_act = x @ self._W_enc + self._b_enc
        return np.maximum(pre_act, 0.0).tolist()

    def decode(self, latent: list[float]) -> list[float]:
        import numpy as np
        z = np.array(latent, dtype="float32")
        return (z @ self._W_dec + self._b_dec).tolist()


def sae_path_for_layer(config: SaeConfig, layer_index: int | None = None) -> str | None:
    if layer_index is not None and config.paths_by_layer:
        return config.paths_by_layer.get(layer_index)
    return config.path


def load_sae(config: SaeConfig, layer_index: int | None = None) -> BaseSae:
    resolved_path = sae_path_for_layer(config, layer_index)
    if config.kind == "identity":
        return IdentitySae(config.input_dim, config.latent_dim)
    if config.kind == "linear_json":
        if not resolved_path:
            raise ValueError("linear_json SAE requires a file path")
        with Path(resolved_path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return LinearJsonSae(
            encoder=payload["encoder"],
            decoder=payload["decoder"],
            encoder_bias=payload.get("encoder_bias"),
            decoder_bias=payload.get("decoder_bias"),
            activation=payload.get("activation", config.activation),
        )
    if config.kind == "gemma_scope":
        if not resolved_path:
            if layer_index is not None and config.paths_by_layer:
                raise ValueError(f"gemma_scope SAE requires a file path for layer {layer_index}")
            raise ValueError("gemma_scope SAE requires a file path")
        return GemmaScopeSae(path=resolved_path)
    if config.kind == "sae_lens":
        if not resolved_path:
            raise ValueError("sae_lens SAE requires a path (directory or .safetensors file)")
        return SaeLensSae(path=resolved_path)
    raise ValueError(f"Unsupported SAE kind: {config.kind}")
