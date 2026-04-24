from __future__ import annotations

import copy
import hashlib
import math
import re
from pathlib import Path
from typing import Any

from rethinking.io_utils import ensure_parent, write_jsonl
from rethinking.metrics import normalize_generated_text, response_features, strip_tag_markup
from rethinking.schemas import QuestionRecord
from rethinking.vector_math import mean

_HASH_TOKEN_RE = re.compile(r"\n+|[a-zA-Z0-9_]+|[^\s]")


def _vector_list(value: Any) -> list[float]:
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return list(value)


def _vector_tensor(value: Any, torch_module, device: str):
    if hasattr(value, "detach"):
        return value.detach().to(device=device, dtype=torch_module.float32)
    return torch_module.tensor(value, device=device, dtype=torch_module.float32)


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Dispatcher LM routing requires torch.") from exc
    return torch


def _require_transformers():
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Transformers dispatcher routing requires transformers. Install real_backends extras first."
        ) from exc
    return transformers


def _resolved_dispatcher_kind(config) -> str:
    kind = str(getattr(config.router_training, "dispatcher_kind", "auto") or "auto").strip().lower()
    if kind != "auto":
        return kind
    if getattr(config.router_training, "dispatcher_model_name", None):
        return "transformers"
    if getattr(config.model_backend, "kind", "mock") == "transformers":
        return "transformers"
    return "mock"


def _resolved_dispatcher_model_name(config) -> str | None:
    configured = getattr(config.router_training, "dispatcher_model_name", None)
    if configured:
        return str(configured)
    if getattr(config.model_backend, "kind", "") == "transformers":
        return str(config.model_backend.model_name)
    return None


def _resolved_dispatcher_device(config) -> str:
    configured = getattr(config.router_training, "dispatcher_device", None)
    if configured:
        return str(configured)  
    return str(getattr(config.model_backend, "device", "cpu") or "cpu")


def _stable_token_id(token: str, vocab_size: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return 2 + (int.from_bytes(digest[:4], "big") % max(vocab_size - 2, 1))


def _clamp_probability(value: float) -> float:
    return min(max(float(value), 1e-6), 1.0 - 1e-6)


def _logit_from_probability(value: float) -> float:
    value = _clamp_probability(value)
    return math.log(value / (1.0 - value))


def _feature_signal_score(features: dict[str, Any]) -> float:
    return (
        0.30 * float(features.get("step_count", 0.0) or 0.0)
        + 0.70 * float(features.get("verification_hits", 0.0) or 0.0)
        + 0.90 * float(features.get("self_correction_hits", 0.0) or 0.0)
        + 0.20 * float(features.get("keyword_signal_hits", 0.0) or 0.0)
        + 0.10 * float(features.get("reasoning_trace_score", 0.0) or 0.0)
    )


def _normalized_strategy_weights(
    chosen: list[tuple[float, str, dict[str, Any]]],
    *,
    concentration: float,
    min_concentration: float,
) -> list[tuple[float, str, dict[str, Any]]]:
    if not chosen:
        return []
    adjusted: list[tuple[float, str, dict[str, Any]]] = []
    effective_concentration = max(float(concentration), float(min_concentration), 1e-6)
    for probability, name, payload in chosen:
        adjusted.append((max(float(probability), 1e-9) ** effective_concentration, name, payload))
    total = sum(weight for weight, _name, _payload in adjusted)
    if total <= 0.0:
        uniform = 1.0 / len(adjusted)
        return [(uniform, name, payload) for _weight, name, payload in adjusted]
    return [(weight / total, name, payload) for weight, name, payload in adjusted]

class _HashTextProcessor:
    def __init__(self, max_text_tokens: int, vocab_size: int) -> None:
        self.max_text_tokens = max(1, int(max_text_tokens))
        self.vocab_size = max(32, int(vocab_size))
        self.pad_token_id = 0
        self.bos_token_id = 1

    def encode_text(self, text: str) -> list[int]:
        tokens = _HASH_TOKEN_RE.findall(text or "")
        ids = [self.bos_token_id]
        for token in tokens[: max(0, self.max_text_tokens - 1)]:
            ids.append(_stable_token_id(token.lower(), self.vocab_size))
        return ids[: self.max_text_tokens] or [self.bos_token_id]

    def pad_batch(self, encoded_rows: list[list[int]], torch_module, device: str):
        max_len = max((len(row) for row in encoded_rows), default=1)
        input_ids = torch_module.full(
            (len(encoded_rows), max_len),
            fill_value=self.pad_token_id,
            device=device,
            dtype=torch_module.long,
        )
        attention_mask = torch_module.zeros((len(encoded_rows), max_len), device=device, dtype=torch_module.float32)
        for row_index, row in enumerate(encoded_rows):
            row = row or [self.bos_token_id]
            input_ids[row_index, : len(row)] = torch_module.tensor(row, device=device, dtype=torch_module.long)
            attention_mask[row_index, : len(row)] = 1.0
        return input_ids, attention_mask


class _TransformersTextProcessor:
    def __init__(self, model_name: str, max_text_tokens: int) -> None:
        transformers = _require_transformers()
        self.max_text_tokens = max(1, int(max_text_tokens))
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            else:  # pragma: no cover
                self.tokenizer.add_special_tokens({"pad_token": "<pad>"})
        self.pad_token_id = int(self.tokenizer.pad_token_id)

    def encode_text(self, text: str) -> list[int]:
        return list(
            self.tokenizer.encode(
                text or "",
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_text_tokens,
            )
        ) or [self.pad_token_id]

    def pad_batch(self, encoded_rows: list[list[int]], torch_module, device: str):
        max_len = max((len(row) for row in encoded_rows), default=1)
        input_ids = torch_module.full(
            (len(encoded_rows), max_len),
            fill_value=self.pad_token_id,
            device=device,
            dtype=torch_module.long,
        )
        attention_mask = torch_module.zeros((len(encoded_rows), max_len), device=device, dtype=torch_module.float32)
        for row_index, row in enumerate(encoded_rows):
            row = row or [self.pad_token_id]
            input_ids[row_index, : len(row)] = torch_module.tensor(row, device=device, dtype=torch_module.long)
            attention_mask[row_index, : len(row)] = 1.0
        return input_ids, attention_mask


class _MockDispatcherBackbone:  # pragma: no cover
    def __init__(self, torch_module, *, vocab_size: int, hidden_size: int, max_positions: int, num_layers: int, num_heads: int) -> None:
        nn = torch_module.nn
        self.hidden_size = int(hidden_size)
        self.token_embeddings = nn.Embedding(vocab_size, self.hidden_size)
        self.position_embeddings = nn.Embedding(max_positions, self.hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=max(1, int(num_heads)),
            dim_feedforward=max(self.hidden_size * 4, 32),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, int(num_layers)))
        self.final_norm = nn.LayerNorm(self.hidden_size)

    def parameters(self):
        yield from self.token_embeddings.parameters()
        yield from self.position_embeddings.parameters()
        yield from self.encoder.parameters()
        yield from self.final_norm.parameters()

    def state_dict(self):
        return {
            "token_embeddings": self.token_embeddings.state_dict(),
            "position_embeddings": self.position_embeddings.state_dict(),
            "encoder": self.encoder.state_dict(),
            "final_norm": self.final_norm.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.token_embeddings.load_state_dict(state_dict["token_embeddings"])
        self.position_embeddings.load_state_dict(state_dict["position_embeddings"])
        self.encoder.load_state_dict(state_dict["encoder"])
        self.final_norm.load_state_dict(state_dict["final_norm"])

    def to(self, device: str):
        self.token_embeddings.to(device)
        self.position_embeddings.to(device)
        self.encoder.to(device)
        self.final_norm.to(device)
        return self

    def train(self, mode: bool = True):
        self.token_embeddings.train(mode)
        self.position_embeddings.train(mode)
        self.encoder.train(mode)
        self.final_norm.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def get_input_embeddings(self):
        return self.token_embeddings

    def forward(self, *, inputs_embeds, attention_mask, torch_module):
        seq_len = int(inputs_embeds.shape[1])
        positions = torch_module.arange(seq_len, device=inputs_embeds.device, dtype=torch_module.long)
        hidden = inputs_embeds + self.position_embeddings(positions).unsqueeze(0)
        causal_mask = torch_module.triu(
            torch_module.ones((seq_len, seq_len), device=inputs_embeds.device, dtype=torch_module.bool),
            diagonal=1,
        )
        key_padding_mask = attention_mask <= 0.0
        hidden = self.encoder(hidden, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        hidden = self.final_norm(hidden)
        return {"last_hidden_state": hidden}

class DispatcherLMRouter:
    def __init__(
        self,
        *,
        backbone_kind: str,
        candidate_vector_dim: int,
        num_candidates: int,
        num_alpha_buckets: int,
        hidden_dim: int,
        max_text_tokens: int,
        mock_vocab_size: int,
        mock_num_layers: int,
        mock_num_heads: int,
        model_name: str | None,
        freeze_backbone: bool,
        device: str,
    ) -> None:
        torch = _require_torch()
        nn = torch.nn
        self._torch = torch
        self.device = str(device)
        self.backbone_kind = str(backbone_kind)
        self.freeze_backbone = bool(freeze_backbone)
        self.num_candidates = max(1, int(num_candidates))
        self.num_alpha_buckets = max(1, int(num_alpha_buckets))
        self.max_text_tokens = max(1, int(max_text_tokens))
        if self.backbone_kind == "transformers":
            transformers = _require_transformers()
            backbone = transformers.AutoModel.from_pretrained(str(model_name))
            hidden_size = int(backbone.config.hidden_size)
            self._backbone = backbone
        else:
            hidden_size = max(16, int(hidden_dim))
            self._backbone = _MockDispatcherBackbone(
                torch,
                vocab_size=max(32, int(mock_vocab_size)),
                hidden_size=hidden_size,
                max_positions=max(16, self.num_candidates + self.max_text_tokens + 8),
                num_layers=max(1, int(mock_num_layers)),
                num_heads=max(1, int(mock_num_heads)),
            )
        self.hidden_size = hidden_size
        if int(candidate_vector_dim) == self.hidden_size:
            self.prefix_projector = None
            self.prefix_projection = "identity"
        else:
            self.prefix_projector = nn.Linear(int(candidate_vector_dim), self.hidden_size, bias=False)
            self.prefix_projection = "linear"
        self.readout_norm = nn.LayerNorm(self.hidden_size)
        self.apply_head = nn.Linear(self.hidden_size, 1)
        self.alpha_head = nn.Linear(self.hidden_size, self.num_alpha_buckets)
        self.mix_head = nn.Linear(self.hidden_size, self.num_candidates)
        if self.freeze_backbone:
            for parameter in self._backbone.parameters():
                parameter.requires_grad = False

    def parameters(self):
        if self.prefix_projector is not None:
            yield from self.prefix_projector.parameters()
        yield from self.readout_norm.parameters()
        yield from self.apply_head.parameters()
        yield from self.alpha_head.parameters()
        yield from self.mix_head.parameters()
        for parameter in self._backbone.parameters():
            if parameter.requires_grad:
                yield parameter

    def state_dict(self) -> dict[str, Any]:
        state = {
            "readout_norm": self.readout_norm.state_dict(),
            "apply_head": self.apply_head.state_dict(),
            "alpha_head": self.alpha_head.state_dict(),
            "mix_head": self.mix_head.state_dict(),
        }
        if self.prefix_projector is not None:
            state["prefix_projector"] = self.prefix_projector.state_dict()
        if self.backbone_kind == "mock" or not self.freeze_backbone:
            state["backbone"] = self._backbone.state_dict()
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.prefix_projector is not None and "prefix_projector" in state_dict:
            self.prefix_projector.load_state_dict(state_dict["prefix_projector"])
        self.readout_norm.load_state_dict(state_dict["readout_norm"])
        self.apply_head.load_state_dict(state_dict["apply_head"])
        self.alpha_head.load_state_dict(state_dict["alpha_head"])
        self.mix_head.load_state_dict(state_dict["mix_head"])
        if "backbone" in state_dict:
            self._backbone.load_state_dict(state_dict["backbone"])

    def to(self, device: str):
        self.device = str(device)
        if hasattr(self._backbone, "to"):
            self._backbone.to(device)
        if self.prefix_projector is not None:
            self.prefix_projector.to(device)
        self.readout_norm.to(device)
        self.apply_head.to(device)
        self.alpha_head.to(device)
        self.mix_head.to(device)
        return self

    def train(self):
        if hasattr(self._backbone, "train"):
            self._backbone.train(not self.freeze_backbone)
        if self.prefix_projector is not None:
            self.prefix_projector.train()
        self.readout_norm.train()
        self.apply_head.train()
        self.alpha_head.train()
        self.mix_head.train()
        return self

    def eval(self):
        if hasattr(self._backbone, "eval"):
            self._backbone.eval()
        if self.prefix_projector is not None:
            self.prefix_projector.eval()
        self.readout_norm.eval()
        self.apply_head.eval()
        self.alpha_head.eval()
        self.mix_head.eval()
        return self

    def _backbone_forward(self, inputs_embeds, attention_mask):
        if self.backbone_kind == "transformers":
            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids = position_ids.clamp(min=0)
            outputs = self._backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
            )
            return {"last_hidden_state": outputs.last_hidden_state}
        return self._backbone.forward(inputs_embeds=inputs_embeds, attention_mask=attention_mask, torch_module=self._torch)

    def forward(self, text_input_ids, text_attention_mask, prefix_vectors, prefix_mask, candidate_mask):
        text_embeds = self._backbone.get_input_embeddings()(text_input_ids)
        prefix_embeds = prefix_vectors if self.prefix_projector is None else self.prefix_projector(prefix_vectors)
        combined_embeds = self._torch.cat([prefix_embeds, text_embeds], dim=1)
        combined_mask = self._torch.cat([prefix_mask, text_attention_mask], dim=1)
        hidden = self._backbone_forward(combined_embeds, combined_mask)["last_hidden_state"]
        prefix_lengths = prefix_mask.sum(dim=1).long()
        text_lengths = text_attention_mask.sum(dim=1).long()
        pooled_index = prefix_lengths + self._torch.clamp(text_lengths - 1, min=0)
        pooled = hidden[self._torch.arange(hidden.shape[0], device=hidden.device), pooled_index]
        pooled = self.readout_norm(pooled)
        mix_logits = self.mix_head(pooled).masked_fill(candidate_mask <= 0.0, float("-inf"))
        return {
            "apply_logits": self.apply_head(pooled).squeeze(-1),
            "alpha_logits": self.alpha_head(pooled),
            "mix_logits": mix_logits,
        }


def _build_text_processor(kind: str, *, config=None, artifact: dict[str, Any] | None = None):
    if kind == "transformers":
        model_name = artifact.get("dispatcher_model_name") if artifact is not None else _resolved_dispatcher_model_name(config)
        max_text_tokens = int(artifact.get("max_text_tokens", 256) if artifact is not None else getattr(config.router_training, "max_text_tokens", 256))
        if not model_name:
            raise ValueError("Transformers dispatcher router requires dispatcher_model_name.")
        return _TransformersTextProcessor(str(model_name), max_text_tokens)
    max_text_tokens = int(artifact.get("max_text_tokens", 256) if artifact is not None else getattr(config.router_training, "max_text_tokens", 256))
    vocab_size = int(artifact.get("dispatcher_vocab_size", 8192) if artifact is not None else getattr(config.router_training, "dispatcher_vocab_size", 8192))
    return _HashTextProcessor(max_text_tokens=max_text_tokens, vocab_size=vocab_size)


def _build_router_model(*, config=None, artifact: dict[str, Any] | None = None, candidate_vector_dim: int, num_candidates: int, num_alpha_buckets: int):
    if artifact is not None:
        kind = str(artifact.get("dispatcher_kind", "mock"))
        model_name = artifact.get("dispatcher_model_name")
        device = str(artifact.get("dispatcher_device", "cpu"))
        hidden_dim = int(artifact.get("dispatcher_hidden_dim", 128))
        max_text_tokens = int(artifact.get("max_text_tokens", 256))
        freeze_backbone = bool(artifact.get("dispatcher_freeze_backbone", True))
        mock_vocab_size = int(artifact.get("dispatcher_vocab_size", 8192))
        mock_num_layers = int(artifact.get("dispatcher_num_layers", 2))
        mock_num_heads = int(artifact.get("dispatcher_num_heads", 4))
    else:
        assert config is not None
        kind = _resolved_dispatcher_kind(config)
        model_name = _resolved_dispatcher_model_name(config)
        device = _resolved_dispatcher_device(config)
        hidden_dim = int(getattr(config.router_training, "hidden_dim", 128))
        max_text_tokens = int(getattr(config.router_training, "max_text_tokens", 256))
        freeze_backbone = bool(getattr(config.router_training, "dispatcher_freeze_backbone", True))
        mock_vocab_size = int(getattr(config.router_training, "dispatcher_vocab_size", 8192))
        mock_num_layers = int(getattr(config.router_training, "dispatcher_num_layers", 2))
        mock_num_heads = int(getattr(config.router_training, "dispatcher_num_heads", 4))
    model = DispatcherLMRouter(
        backbone_kind=kind,
        candidate_vector_dim=int(candidate_vector_dim),
        num_candidates=int(num_candidates),
        num_alpha_buckets=int(num_alpha_buckets),
        hidden_dim=hidden_dim,
        max_text_tokens=max_text_tokens,
        mock_vocab_size=mock_vocab_size,
        mock_num_layers=mock_num_layers,
        mock_num_heads=mock_num_heads,
        model_name=model_name,
        freeze_backbone=freeze_backbone,
        device=device,
    )
    model.to(model.device)
    return model

class OnlineDispatcherPolicyRuntime:
    def __init__(self, *, model: DispatcherLMRouter, text_processor, artifact: dict[str, Any]) -> None:
        self._torch = _require_torch()
        self.model = model
        self.text_processor = text_processor
        self.artifact = artifact
        self.device = str(model.device)
        self.candidate_names = [str(name) for name in artifact.get("candidate_names", [])]
        self.alpha_buckets = [float(value) for value in artifact.get("alpha_buckets", [0.0])]
        self.reset_episode()

    def reset_episode(self) -> None:
        self._episode_step_log_probs: list[Any] = []
        self.step_records: list[dict[str, Any]] = []
        self.step_count = 0
        self.apply_count = 0

    def resolve_update(self, payloads: list[dict[str, Any]], *, context_text: str | None, top_n: int):
        torch = self._torch
        candidate_vector_dim = int(self.artifact.get("candidate_vector_dim", 1))
        by_name = {str(item["name"]): item for item in payloads}
        zero = [0.0 for _ in range(candidate_vector_dim)]
        prefix_vectors: list[list[float]] = []
        candidate_mask: list[float] = []
        for name in self.candidate_names:
            item = by_name.get(name)
            if item is None:
                prefix_vectors.append(list(zero))
                candidate_mask.append(0.0)
                continue
            vector = _vector_list(item["vector"])
            vector = list(vector[:candidate_vector_dim])
            if len(vector) < candidate_vector_dim:
                vector.extend([0.0] * (candidate_vector_dim - len(vector)))
            prefix_vectors.append(vector)
            candidate_mask.append(1.0)
        text_ids = self.text_processor.encode_text(context_text or "")
        text_input_ids, text_attention_mask = self.text_processor.pad_batch([text_ids], torch, self.device)
        prefix_tensor = torch.tensor([prefix_vectors], device=self.device, dtype=torch.float32)
        prefix_mask = torch.tensor([candidate_mask], device=self.device, dtype=torch.float32)
        candidate_mask_tensor = torch.tensor([candidate_mask], device=self.device, dtype=torch.float32)
        # 训练阶段 model.train() 在外层统一设置,这里不再每 step 切换,避免对 dropout 的 backbone 反复切换模式。
        with torch.enable_grad():
            outputs = self.model.forward(text_input_ids, text_attention_mask, prefix_tensor, prefix_mask, candidate_mask_tensor)
        step_log_probs: list[Any] = []
        threshold = float(self.artifact.get("apply_threshold", 0.5))
        threshold_logit = _logit_from_probability(threshold)
        apply_logits = outputs["apply_logits"][0]
        apply_prob = float(torch.sigmoid(apply_logits).detach().item())
        apply_decision_logits = apply_logits - apply_logits.new_tensor(threshold_logit)
        apply_decision_prob = float(torch.sigmoid(apply_decision_logits).detach().item())
        apply_dist = torch.distributions.Bernoulli(logits=apply_decision_logits)
        apply_sample = apply_dist.sample()
        step_log_probs.append(apply_dist.log_prob(apply_sample))
        apply_entropy = float(apply_dist.entropy().detach().item())
        apply_kl_penalty = (
            (_clamp_probability(apply_decision_prob) * math.log(_clamp_probability(apply_decision_prob) / 0.5))
            + ((1.0 - _clamp_probability(apply_decision_prob)) * math.log((1.0 - _clamp_probability(apply_decision_prob)) / 0.5))
        )
        step_record = {
            "applied": False,
            "selected_alpha": 0.0,
            "selected_count": 0,
            "probability_reward_basis": 0.0,
            "norm_penalty_basis": 0.0,
            "entropy_bonus_basis": apply_entropy,
            "kl_penalty_basis": apply_kl_penalty,
        }
        route_info = {
            "selected": [],
            "strategy_weights": [],
            "candidate_scores": [
                {
                    "name": str(item["name"]),
                    "behavior_label": item.get("behavior_label"),
                    "score": float(item.get("score", 0.0)),
                    "vector": _vector_list(item["vector"]),
                }
                for item in payloads
            ],
            "policy": "dispatcher_lm_online",
            "policy_outputs": {
                "apply_prob": apply_prob,
                "apply_threshold": threshold,
                "apply_decision_prob": apply_decision_prob,
            },
        }
        if float(apply_sample.item()) < 0.5:
            self._episode_step_log_probs.append(torch.stack(step_log_probs).sum())
            self.step_records.append(step_record)
            self.step_count += 1
            return None, route_info
        alpha_logits = outputs["alpha_logits"][0]
        alpha_probs = torch.softmax(alpha_logits, dim=-1)
        alpha_dist = torch.distributions.Categorical(logits=alpha_logits)
        alpha_index_tensor = alpha_dist.sample()
        alpha_index = int(alpha_index_tensor.item())
        step_log_probs.append(alpha_dist.log_prob(alpha_index_tensor))
        selected_alpha = float(self.alpha_buckets[min(max(alpha_index, 0), len(self.alpha_buckets) - 1)])
        step_record["selected_alpha"] = selected_alpha
        step_record["entropy_bonus_basis"] += float(alpha_dist.entropy().detach().item())
        alpha_uniform = 1.0 / max(len(self.alpha_buckets), 1)
        step_record["kl_penalty_basis"] += float(
            torch.sum(alpha_probs * torch.log((alpha_probs + 1e-9) / alpha_uniform)).detach().item()
        )
        route_info["policy_outputs"].update({
            "alpha_buckets": list(self.alpha_buckets),
            "alpha_index": alpha_index,
            "selected_alpha": selected_alpha,
        })
        if selected_alpha <= 0.0:
            self._episode_step_log_probs.append(torch.stack(step_log_probs).sum())
            self.step_records.append(step_record)
            self.step_count += 1
            return None, route_info
        active_indices = [index for index, value in enumerate(candidate_mask) if value > 0.0]
        if not active_indices:
            self._episode_step_log_probs.append(torch.stack(step_log_probs).sum())
            self.step_records.append(step_record)
            self.step_count += 1
            return None, route_info
        chosen: list[tuple[float, str, dict[str, Any]]] = []
        working_logits = outputs["mix_logits"][0]
        mix_probs = torch.softmax(working_logits, dim=-1)
        active_mix_probs = mix_probs[active_indices]
        active_mix_probs = active_mix_probs / active_mix_probs.sum().clamp(min=1e-9)
        active_uniform = 1.0 / max(len(active_indices), 1)
        step_record["entropy_bonus_basis"] += float(
            (-(active_mix_probs * torch.log(active_mix_probs + 1e-9)).sum()).detach().item()
        )
        step_record["kl_penalty_basis"] += float(
            torch.sum(active_mix_probs * torch.log((active_mix_probs + 1e-9) / active_uniform)).detach().item()
        )
        for _ in range(min(max(1, int(top_n)), len(active_indices))):
            masked_logits = working_logits.clone()
            for index in range(masked_logits.shape[0]):
                if index not in active_indices:
                    masked_logits[index] = float("-inf")
            mix_dist = torch.distributions.Categorical(logits=masked_logits)
            chosen_tensor = mix_dist.sample()
            chosen_index = int(chosen_tensor.item())
            step_log_probs.append(mix_dist.log_prob(chosen_tensor))
            probability = float(torch.softmax(masked_logits, dim=-1)[chosen_index].detach().item())
            payload = by_name.get(self.candidate_names[chosen_index])
            if payload is not None:
                chosen.append((probability, self.candidate_names[chosen_index], payload))
            active_indices.remove(chosen_index)
        if not chosen:
            self._episode_step_log_probs.append(torch.stack(step_log_probs).sum())
            self.step_records.append(step_record)
            self.step_count += 1
            return None, route_info
        normalized = _normalized_strategy_weights(
            chosen,
            concentration=float(self.artifact.get("strategy_concentration", 12.0)),
            min_concentration=float(self.artifact.get("min_strategy_concentration", 0.05)),
        )
        update = None
        for weight, _name, payload in normalized:
            vector_tensor = _vector_tensor(payload["vector"], torch, self.device)
            update = vector_tensor * weight if update is None else update + (vector_tensor * weight)
        assert update is not None
        scaled_update = update * selected_alpha
        intervention_strength = self.artifact.get("intervention_strength")
        scaled_norm = float(scaled_update.norm().detach().item())
        if intervention_strength is not None and float(intervention_strength) > 0.0 and scaled_norm > 0.0:
            scaled_update = scaled_update * (float(intervention_strength) / scaled_norm)
            scaled_norm = float(scaled_update.norm().detach().item())
        strategy_weights = [
            {
                "name": name,
                "behavior_label": payload.get("behavior_label"),
                "score": float(payload.get("score", 0.0)),
                "weight": float(weight),
            }
            for weight, name, payload in normalized
        ]
        step_record.update(
            {
                "applied": True,
                "selected_count": len(strategy_weights),
                # 用 max(weight) 作为置信度信号:mixture 越集中,probability_reward 越高(1/N 均匀时最小)。
                "probability_reward_basis": max((weight for weight, _name, _payload in normalized), default=0.0),
                "norm_penalty_basis": scaled_norm,
            }
        )
        route_info["selected"] = list(strategy_weights)
        route_info["strategy_weights"] = list(strategy_weights)
        route_info["policy_outputs"].update(
            {
                "strategy_concentration": float(self.artifact.get("strategy_concentration", 12.0)),
                "min_strategy_concentration": float(self.artifact.get("min_strategy_concentration", 0.05)),
                "intervention_strength": intervention_strength,
            }
        )
        self._episode_step_log_probs.append(torch.stack(step_log_probs).sum())
        self.step_records.append(step_record)
        self.step_count += 1
        self.apply_count += 1
        return scaled_update.detach(), route_info

    def episode_loss(self, step_rewards: list[float], baseline: float):
        if not self._episode_step_log_probs:
            return None
        gamma = float(self.artifact.get("reward_discount", 1.0))
        usable_rewards = list(step_rewards[: len(self._episode_step_log_probs)])
        if len(usable_rewards) < len(self._episode_step_log_probs):
            usable_rewards.extend([0.0] * (len(self._episode_step_log_probs) - len(usable_rewards)))
        discounted_returns: list[float] = []
        running = 0.0
        for reward in reversed(usable_rewards):
            running = float(reward) + (gamma * running)
            discounted_returns.append(running)
        discounted_returns.reverse()
        terms = [
            -(log_prob * float(ret - baseline))
            for log_prob, ret in zip(self._episode_step_log_probs, discounted_returns)
        ]
        return self._torch.stack(terms).sum()


def train_dispatcher_lm_router_online(
    questions: list[QuestionRecord],
    candidate_payloads: list[dict[str, Any]],
    config,
    *,
    model_backend,
    score_response,
    baseline_correct_by_question: dict[str, bool],
    baseline_features_by_question: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    torch = _require_torch()
    if not questions:
        raise ValueError("Online dispatcher training requires at least one question.")
    candidate_names = [str(payload["name"]) for payload in candidate_payloads]
    candidate_vector_dim = max((len(list(payload.get("vector", []))) for payload in candidate_payloads), default=1)
    alpha_buckets = sorted({float(alpha) for alpha in (getattr(config.router_training, "alpha_grid", None) or [0.0, getattr(config.evaluation, "primary_alpha", 1.0)])})
    text_processor = _build_text_processor(_resolved_dispatcher_kind(config), config=config)
    model = _build_router_model(config=config, candidate_vector_dim=candidate_vector_dim, num_candidates=max(len(candidate_names), 1), num_alpha_buckets=max(len(alpha_buckets), 1))
    optimizer = torch.optim.AdamW(
        list(model.parameters()),
        lr=float(getattr(config.router_training, "learning_rate", 1e-3)),
        weight_decay=float(getattr(config.router_training, "weight_decay", 0.0)),
    )
    batch_size = max(1, int(getattr(config.router_training, "batch_size", 8)))
    seed = int(getattr(config.router_training, "seed", 0))
    generator = torch.Generator().manual_seed(seed)
    train_ratio = min(max(float(getattr(config.router_training, "train_ratio", 1.0)), 0.0), 1.0)
    questions_for_training = list(questions)
    if 0.0 < train_ratio < 1.0:
        subset_size = max(1, int(round(len(questions_for_training) * train_ratio)))
        subset_indices = torch.randperm(len(questions_for_training), generator=generator)[:subset_size].tolist()
        questions_for_training = [questions_for_training[index] for index in subset_indices]
    reward_baseline = 0.0
    baseline_momentum = 0.9
    best_epoch_reward = float("-inf")
    best_state: dict[str, Any] | None = None
    total_reward = 0.0
    total_step_reward = 0.0
    total_probability_reward = 0.0
    total_kl_penalty = 0.0
    total_correct = 0
    total_baseline_correct = 0
    total_apply_steps = 0
    total_step_count = 0
    episode_count = 0
    fixed_count = 0
    regressed_count = 0
    unchanged_count = 0
    process_reward_weight = float(getattr(config.router_training, "process_reward_weight", 0.10))
    terminal_reward_weight = float(getattr(config.router_training, "terminal_reward_weight", 1.0))
    norm_penalty_weight = float(getattr(config.router_training, "norm_penalty_weight", 0.01))
    entropy_bonus_weight = float(getattr(config.router_training, "entropy_bonus_weight", 0.0))
    probability_reward_weight = float(getattr(config.router_training, "probability_reward_weight", 0.0))
    kl_penalty_weight = float(getattr(config.router_training, "kl_penalty_weight", 0.0))
    reward_discount = float(getattr(config.router_training, "reward_discount", 1.0))
    artifact_path = Path(config.paths.router_artifact_path).expanduser()
    training_trace_path = ensure_parent(artifact_path.with_name(f"{artifact_path.stem}_training_trace.jsonl"))
    training_trace_rows: list[dict[str, Any]] = []
    # 整个训练期间 router 保持 train 模式,最后再 eval。
    model.train()
    for _epoch in range(max(1, int(getattr(config.router_training, "train_epochs", 1)))):
        permutation = torch.randperm(len(questions_for_training), generator=generator).tolist()
        optimizer.zero_grad()
        pending_count = 0
        epoch_reward = 0.0
        for index in permutation:
            question = questions_for_training[index]
            runtime_artifact = {
                "type": "dispatcher_lm_policy",
                "candidate_names": list(candidate_names),
                "alpha_buckets": list(alpha_buckets),
                "candidate_vector_dim": candidate_vector_dim,
                "top_n": int(getattr(config.router_training, "top_n", 1)),
                "apply_threshold": float(getattr(config.router_training, "gate_threshold", 0.5)),
                "intervention_strength": getattr(config.router_training, "intervention_strength", None),
                "strategy_concentration": float(getattr(config.router_training, "strategy_concentration", 12.0)),
                "min_strategy_concentration": float(getattr(config.router_training, "min_strategy_concentration", 0.05)),
                "reward_discount": reward_discount,
            }
            runtime = OnlineDispatcherPolicyRuntime(model=model, text_processor=text_processor, artifact=runtime_artifact)
            runtime_artifact["__dispatcher_online_runtime__"] = runtime
            from rethinking.model_backends import InjectionSpec
            response = model_backend.generate_response(
                question,
                "direct",
                injection=InjectionSpec(
                    vector=[0.0 for _ in range(candidate_vector_dim)],
                    alpha=max(alpha_buckets) if alpha_buckets else 0.0,
                    name="dispatcher",
                    token_policy="step_boundary",
                    hook_module=config.model_backend.hook_module,
                    candidates=[
                        {
                            "name": str(payload["name"]),
                            "behavior_label": payload.get("behavior_label"),
                            "vector": list(payload["vector"]),
                        }
                        for payload in candidate_payloads
                    ],
                    routing_top_n=int(getattr(config.router_training, "top_n", 1)),
                    learned_router=runtime_artifact,
                    trace_events=[],
                ),
                generation_options={"seed": seed + episode_count},
            )
            _final_answer, correct = score_response(question, response)
            baseline_correct = bool(baseline_correct_by_question.get(question.id, False))
            baseline_features = dict((baseline_features_by_question or {}).get(question.id, {}))
            final_features = response_features(strip_tag_markup(normalize_generated_text(response)))
            terminal_reward = terminal_reward_weight * float(int(correct) - int(baseline_correct))
            process_reward = process_reward_weight * (
                _feature_signal_score(final_features) - _feature_signal_score(baseline_features)
            )
            step_rewards: list[float] = []
            for step_record in runtime.step_records:
                probability_reward = probability_reward_weight * float(step_record.get("probability_reward_basis", 0.0))
                entropy_bonus = entropy_bonus_weight * float(step_record.get("entropy_bonus_basis", 0.0))
                kl_penalty = kl_penalty_weight * float(step_record.get("kl_penalty_basis", 0.0))
                norm_penalty = norm_penalty_weight * float(step_record.get("norm_penalty_basis", 0.0))
                step_rewards.append(probability_reward + entropy_bonus - kl_penalty - norm_penalty)
            if step_rewards:
                step_rewards[-1] += terminal_reward + process_reward
            episode_reward = float(sum(step_rewards))
            loss = runtime.episode_loss(step_rewards, reward_baseline)
            reward_baseline = (baseline_momentum * reward_baseline) + ((1.0 - baseline_momentum) * episode_reward)
            total_reward += episode_reward
            epoch_reward += episode_reward
            total_correct += int(correct)
            total_baseline_correct += int(baseline_correct)
            total_apply_steps += runtime.apply_count
            total_step_count += runtime.step_count
            episode_count += 1
            if correct and not baseline_correct:
                fixed_count += 1
            elif baseline_correct and not correct:
                regressed_count += 1
            else:
                unchanged_count += 1
            gamma = reward_discount
            discounted_returns: list[float] = []
            running = 0.0
            for reward in reversed(step_rewards):
                running = float(reward) + (gamma * running)
                discounted_returns.append(running)
            discounted_returns.reverse()
            total_step_reward += float(sum(step_rewards))
            total_probability_reward += float(
                sum(
                    probability_reward_weight * float(step_record.get("probability_reward_basis", 0.0))
                    for step_record in runtime.step_records
                )
            )
            total_kl_penalty += float(
                sum(
                    kl_penalty_weight * float(step_record.get("kl_penalty_basis", 0.0))
                    for step_record in runtime.step_records
                )
            )
            for step_index, step_record in enumerate(runtime.step_records):
                training_trace_rows.append(
                    {
                        "epoch": int(_epoch),
                        "episode_index": int(episode_count - 1),
                        "sample_id": question.id,
                        "step_index": step_index,
                        "applied": bool(step_record.get("applied", False)),
                        "selected_alpha": float(step_record.get("selected_alpha", 0.0) or 0.0),
                        "selected_count": int(step_record.get("selected_count", 0) or 0),
                        "step_reward": float(step_rewards[step_index]) if step_index < len(step_rewards) else 0.0,
                        "discounted_return": float(discounted_returns[step_index]) if step_index < len(discounted_returns) else 0.0,
                        "step_terminal_reward": float(terminal_reward if step_index == max(len(runtime.step_records) - 1, 0) else 0.0),
                        "step_process_reward": float(process_reward if step_index == max(len(runtime.step_records) - 1, 0) else 0.0),
                        "step_probability_reward": probability_reward_weight * float(step_record.get("probability_reward_basis", 0.0)),
                        "step_entropy_bonus": entropy_bonus_weight * float(step_record.get("entropy_bonus_basis", 0.0)),
                        "step_kl_penalty": kl_penalty_weight * float(step_record.get("kl_penalty_basis", 0.0)),
                        "step_norm_penalty": norm_penalty_weight * float(step_record.get("norm_penalty_basis", 0.0)),
                    }
                )
            if loss is not None:
                # 梯度累积:每个 episode 立刻 backward 释放 computation graph,
                # 累到 batch_size 再 step,避免真实 backbone 下多 episode 图同时驻留显存 OOM。
                (loss / float(batch_size)).backward()
                pending_count += 1
                if pending_count >= batch_size:
                    optimizer.step()
                    optimizer.zero_grad()
                    pending_count = 0
        if pending_count > 0:
            optimizer.step()
            optimizer.zero_grad()
            pending_count = 0
        mean_epoch_reward = epoch_reward / max(len(permutation), 1)
        if mean_epoch_reward > best_epoch_reward:
            best_epoch_reward = mean_epoch_reward
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    weights_path = ensure_parent(artifact_path.with_suffix(".pt"))
    torch.save({"state_dict": model.state_dict()}, weights_path)
    write_jsonl(training_trace_path, training_trace_rows)
    return {
        "type": "dispatcher_lm_policy",
        "policy_family": "strategy_allocator",
        "strategy_weight_mode": "softmax",
        "training_mode": "online_reinforce",
        "candidate_names": list(candidate_names),
        "alpha_buckets": list(alpha_buckets),
        "candidate_vector_dim": candidate_vector_dim,
        "max_text_tokens": int(getattr(config.router_training, "max_text_tokens", 256)),
        "dispatcher_kind": _resolved_dispatcher_kind(config),
        "dispatcher_model_name": _resolved_dispatcher_model_name(config),
        "dispatcher_device": _resolved_dispatcher_device(config),
        "dispatcher_hidden_dim": int(getattr(config.router_training, "hidden_dim", 128)),
        "dispatcher_freeze_backbone": bool(getattr(config.router_training, "dispatcher_freeze_backbone", True)),
        "dispatcher_vocab_size": int(getattr(config.router_training, "dispatcher_vocab_size", 8192)),
        "dispatcher_num_layers": int(getattr(config.router_training, "dispatcher_num_layers", 2)),
        "dispatcher_num_heads": int(getattr(config.router_training, "dispatcher_num_heads", 4)),
        "prefix_projection": model.prefix_projection,
        "weights_path": str(weights_path),
        "training_trace_path": str(training_trace_path),
        "training_question_count": len(questions_for_training),
        "top_n": int(getattr(config.router_training, "top_n", 1)),
        "apply_threshold": float(getattr(config.router_training, "gate_threshold", 0.5)),
        "intervention_strength": getattr(config.router_training, "intervention_strength", None),
        "strategy_concentration": float(getattr(config.router_training, "strategy_concentration", 12.0)),
        "min_strategy_concentration": float(getattr(config.router_training, "min_strategy_concentration", 0.05)),
        "reward_terms": {
            "step_process_shaping": process_reward_weight > 0.0,
            "process_reward_mode": "feature_delta_with_terminal_bonus",
            "final_correct_delta": terminal_reward_weight,
            "process_reward_weight": process_reward_weight,
            "norm_penalty_weight": norm_penalty_weight,
            "entropy_bonus_weight": entropy_bonus_weight,
            "probability_reward_weight": probability_reward_weight,
            "kl_penalty_weight": kl_penalty_weight,
            "reward_discount": reward_discount,
        },
        "metrics": {
            "average_reward": total_reward / float(max(episode_count, 1)),
            "average_step_reward": total_step_reward / float(max(total_step_count, 1)),
            "average_probability_reward": total_probability_reward / float(max(episode_count, 1)),
            "average_kl_penalty": total_kl_penalty / float(max(episode_count, 1)),
            "final_accuracy": total_correct / float(max(episode_count, 1)),
            "baseline_accuracy": total_baseline_correct / float(max(episode_count, 1)),
            "average_apply_steps": total_apply_steps / float(max(episode_count, 1)),
            "average_step_count": total_step_count / float(max(episode_count, 1)),
            "episode_count": episode_count,
            "fixed_count": fixed_count,
            "regressed_count": regressed_count,
            "unchanged_count": unchanged_count,
            "best_epoch_reward": best_epoch_reward,
            "reward_baseline": reward_baseline,
        },
    }

class DispatcherLMRuntime:
    def __init__(self, artifact: dict[str, Any]) -> None:
        torch = _require_torch()
        self._torch = torch
        self.artifact = artifact
        self.device = str(artifact.get("dispatcher_device", "cpu"))
        self.candidate_names = [str(name) for name in artifact.get("candidate_names", [])]
        self.alpha_buckets = [float(value) for value in artifact.get("alpha_buckets", [0.0])]
        self.model = _build_router_model(
            artifact=artifact,
            candidate_vector_dim=int(artifact.get("candidate_vector_dim", 1)),
            num_candidates=max(len(self.candidate_names), 1),
            num_alpha_buckets=max(len(self.alpha_buckets), 1),
        )
        payload = torch.load(Path(str(artifact["weights_path"])).expanduser(), map_location=self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.text_processor = _build_text_processor(str(artifact.get("dispatcher_kind", "mock")), artifact=artifact)

    def resolve_update(self, payloads: list[dict[str, Any]], *, context_text: str | None, top_n: int):
        torch = self._torch
        candidate_vector_dim = int(self.artifact.get("candidate_vector_dim", 1))
        by_name = {str(item["name"]): item for item in payloads}
        zero = [0.0 for _ in range(candidate_vector_dim)]
        prefix_vectors: list[list[float]] = []
        candidate_mask: list[float] = []
        for name in self.candidate_names:
            item = by_name.get(name)
            if item is None:
                prefix_vectors.append(list(zero))
                candidate_mask.append(0.0)
                continue
            vector = _vector_list(item["vector"])
            vector = list(vector[:candidate_vector_dim])
            if len(vector) < candidate_vector_dim:
                vector.extend([0.0] * (candidate_vector_dim - len(vector)))
            prefix_vectors.append(vector)
            candidate_mask.append(1.0)
        text_ids = self.text_processor.encode_text(context_text or "")
        text_input_ids, text_attention_mask = self.text_processor.pad_batch([text_ids], torch, self.device)
        prefix_tensor = torch.tensor([prefix_vectors], device=self.device, dtype=torch.float32)
        prefix_mask = torch.tensor([candidate_mask], device=self.device, dtype=torch.float32)
        candidate_mask_tensor = torch.tensor([candidate_mask], device=self.device, dtype=torch.float32)
        with torch.no_grad():
            outputs = self.model.forward(text_input_ids, text_attention_mask, prefix_tensor, prefix_mask, candidate_mask_tensor)
            raw_apply_prob = float(torch.sigmoid(outputs["apply_logits"])[0].item())
            threshold = float(self.artifact.get("apply_threshold", 0.5))
            decision_logits = outputs["apply_logits"][0] - outputs["apply_logits"][0].new_tensor(_logit_from_probability(threshold))
            apply_prob = float(torch.sigmoid(decision_logits).item())
            alpha_index = int(torch.argmax(outputs["alpha_logits"], dim=-1).item())
            selected_alpha = float(self.alpha_buckets[min(max(alpha_index, 0), len(self.alpha_buckets) - 1)])
            mix_probs = torch.softmax(outputs["mix_logits"], dim=-1)[0]
        ranked: list[tuple[float, str, dict[str, Any]]] = []
        for index, name in enumerate(self.candidate_names):
            item = by_name.get(name)
            if item is not None:
                ranked.append((float(mix_probs[index].item()), name, item))
        ranked.sort(reverse=True, key=lambda item: item[0])
        chosen = ranked[: max(1, int(top_n))]
        normalized = _normalized_strategy_weights(
            chosen,
            concentration=float(self.artifact.get("strategy_concentration", 12.0)),
            min_concentration=float(self.artifact.get("min_strategy_concentration", 0.05)),
        ) if chosen else []
        strategy_weights = [
            {
                "name": name,
                "behavior_label": item.get("behavior_label"),
                "score": float(item.get("score", 0.0)),
                "weight": float(weight),
            }
            for weight, name, item in normalized
        ]
        route_info = {
            "selected": [],
            "strategy_weights": list(strategy_weights),
            "candidate_scores": [
                {
                    "name": str(item["name"]),
                    "behavior_label": item.get("behavior_label"),
                    "score": float(item.get("score", 0.0)),
                    "vector": _vector_list(item["vector"]),
                }
                for item in payloads
            ],
            "policy": "dispatcher_lm",
            "policy_outputs": {
                "raw_apply_prob": raw_apply_prob,
                "apply_prob": apply_prob,
                "apply_threshold": threshold,
                "alpha_buckets": list(self.alpha_buckets),
                "alpha_index": alpha_index,
                "selected_alpha": selected_alpha,
                "strategy_concentration": float(self.artifact.get("strategy_concentration", 12.0)),
                "min_strategy_concentration": float(self.artifact.get("min_strategy_concentration", 0.05)),
                "intervention_strength": self.artifact.get("intervention_strength"),
            },
        }
        if apply_prob < 0.5 or selected_alpha <= 0.0 or not normalized:
            return None, route_info
        update = None
        for weight, _name, item in normalized:
            vector_tensor = _vector_tensor(item["vector"], torch, self.device)
            update = vector_tensor * weight if update is None else update + (vector_tensor * weight)
        assert update is not None
        scaled_update = update * selected_alpha
        intervention_strength = self.artifact.get("intervention_strength")
        scaled_norm = float(scaled_update.norm().detach().item())
        if intervention_strength is not None and float(intervention_strength) > 0.0 and scaled_norm > 0.0:
            scaled_update = scaled_update * (float(intervention_strength) / scaled_norm)
        route_info["selected"] = list(strategy_weights)
        route_info["strategy_weights"] = list(strategy_weights)
        return scaled_update, route_info


def ensure_dispatcher_runtime(artifact: dict[str, Any]) -> DispatcherLMRuntime:
    runtime = artifact.get("__dispatcher_runtime__")
    if isinstance(runtime, DispatcherLMRuntime):
        return runtime
    runtime = DispatcherLMRuntime(artifact)
    artifact["__dispatcher_runtime__"] = runtime
    return runtime
