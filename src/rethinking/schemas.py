from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class QuestionRecord:
    id: str
    question: str
    gold_answer: str
    task_bucket: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "QuestionRecord":
        return cls(
            id=str(payload["id"]),
            question=str(payload["question"]),
            gold_answer=str(payload["gold_answer"]),
            task_bucket=str(payload.get("task_bucket", "unknown")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaggedTrajectoryRecord:
    id: str
    response: str
    format_valid: bool = True
    tagged_spans: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    cache_signature: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaggedTrajectoryRecord":
        raw_tagged_spans = payload.get("tagged_spans", {})
        tagged_spans = {
            str(label): [dict(span) for span in spans]
            for label, spans in dict(raw_tagged_spans).items()
        } if isinstance(raw_tagged_spans, dict) else {}
        return cls(
            id=str(payload["id"]),
            response=str(payload["response"]),
            format_valid=bool(payload.get("format_valid", True)),
            tagged_spans=tagged_spans,
            cache_signature=payload.get("cache_signature"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LabelVectorRecord:
    label_name: str
    relevant_count: int
    irrelevant_count: int
    sample_count: int
    latent_dim: int
    top_k: int
    latent_diff: list[float]
    latent_diff_top_indices: list[int]
    latent_diff_top_values: list[float]
    sparse_latent: list[float]
    decoded_vector: list[float]
    label_keywords: list[str] = field(default_factory=list)
    keyword_mean_activation: list[float] = field(default_factory=list)
    non_keyword_mean_activation: list[float] = field(default_factory=list)
    reason_scores: list[float] = field(default_factory=list)
    candidate_top_k: int = 50
    feature_selection_method: str = "reason_score_lightweight"
    feature_min_coverage: float = 0.05
    feature_min_purity: float = 1.0
    candidate_features: list[dict[str, Any]] = field(default_factory=list)
    selected_features: list[dict[str, Any]] = field(default_factory=list)
    selected_feature_count: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LabelVectorRecord":
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaggedVectorArtifact:
    experiment_name: str
    layer_index: int
    token_span_policy: str
    extraction_space: str
    hidden_dim: int
    latent_dim: int
    latent_top_k: int
    label_vectors: dict[str, dict[str, Any]] = field(default_factory=dict)
    primary_label: str | None = None
    selected_label: str | None = None
    selected_alpha: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaggedVectorArtifact":
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionRecord:
    sample_id: str
    condition: str
    task_bucket: str
    response: str
    final_answer: str
    correct: bool
    alpha: float
    vector_name: str | None
    features: dict[str, Any]
    routing_events: list[dict[str, Any]] = field(default_factory=list)
    question_text: str | None = None
    eval_suite_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
