from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rethinking.io_utils import read_json


@dataclass
class GeneratorConfig:
    kind: str = "mock"
    model: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    bypass_proxy: bool = False
    timeout_seconds: int = 60
    samples_per_question: int = 1
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    response_mode: str = "tagged_reasoning"


@dataclass
class ModelBackendConfig:
    kind: str = "mock"
    model_name: str = "mock-reasoner"
    device: str = "cpu"
    layer_index: int = 0
    hook_module: str | None = None
    injection_token_policy: str = "last_token"
    max_new_tokens: int = 256
    temperature: float = 0.0


@dataclass
class SaeConfig:
    kind: str = "identity"
    path: str | None = None
    paths_by_layer: dict[int, str] = field(default_factory=dict)
    input_dim: int = 16
    latent_dim: int = 16
    activation: str = "relu"


@dataclass
class PathsConfig:
    trajectory_path: str | None
    tuning_question_path: str
    eval_question_path: str
    vector_path: str
    predictions_path: str
    summary_path: str
    routing_trace_path: str | None = None
    status_path: str | None = None
    router_artifact_path: str | None = None


@dataclass
class VectorConfig:
    layer_indices: list[int] = field(default_factory=list)
    tag_labels: list[str] = field(default_factory=list)
    label_keywords: dict[str, list[str]] = field(default_factory=dict)
    span_window_tolerance: int = 8
    require_boxed_final_answer: bool = True
    latent_top_k: int = 50
    candidate_top_k: int = 50
    keyword_context_window_tokens: int = 2
    reason_score_entropy_alpha: float = 1.0
    feature_min_coverage: float = 0.05
    feature_min_purity: float = 1.0
    feature_stability_max: float = 3.0
    single_feature_validation_alpha: float | None = None
    single_feature_validation_max_questions: int = 0
    single_feature_validation_min_score_delta: float = 0.0
    primary_label: str | None = None


@dataclass
class EvaluationConfig:
    alpha_grid: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0])
    primary_alpha: float = 1.0
    variant_names: list[str] = field(default_factory=list)
    conditions: list[str] = field(
        default_factory=lambda: ["base", "injected_static", "injected_dynamic"]
    )
    max_eval_questions: int = 0
    eval_suites: list[dict[str, Any]] = field(default_factory=list)
    selection_mode: str = "tuning"
    composite_vector_injection: bool = False


@dataclass
class RouterTrainingConfig:
    dataset_split: str = "tuning"
    alpha_grid: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.2, 0.4])
    train_ratio: float = 1.0
    dispatcher_kind: str = "auto"
    dispatcher_model_name: str | None = None
    dispatcher_device: str | None = None
    dispatcher_freeze_backbone: bool = True
    dispatcher_vocab_size: int = 8192
    dispatcher_num_layers: int = 2
    dispatcher_num_heads: int = 4
    max_questions: int = 0
    train_epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    hidden_dim: int = 64
    top_n: int = 2
    gate_threshold: float = 0.5
    intervention_strength: float | None = None
    strategy_concentration: float = 12.0
    min_strategy_concentration: float = 0.05
    process_reward_weight: float = 0.10
    terminal_reward_weight: float = 1.0
    norm_penalty_weight: float = 0.01
    entropy_bonus_weight: float = 0.0
    probability_reward_weight: float = 0.0
    kl_penalty_weight: float = 0.0
    reward_discount: float = 1.0
    max_text_tokens: int = 512
    seed: int = 0


@dataclass
class TrainMixConfig:
    output_all_path: str | None = None
    output_balanced_path: str | None = None
    output_tuning_path: str | None = None
    manifest_path: str | None = None
    allow_gsm8k_fallback_tuning: bool = True
    max_per_source: dict[str, int] = field(default_factory=dict)
    tuning_per_source: dict[str, int] = field(default_factory=dict)
    gsm8k_source: str = "openai/gsm8k"
    gsm8k_config: str = "main"
    math_source: str = "EleutherAI/hendrycks_math"
    math_subjects: list[str] = field(
        default_factory=lambda: [
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ]
    )
    aime_source: str = "math-ai/aime25"
    aime_split: str = "test"
    gpqa_source: str = "zekeZZ/gpqa_all"
    gpqa_config: str = "gpqa-all"


@dataclass
class ExperimentConfig:
    experiment_name: str
    generator: GeneratorConfig
    model_backend: ModelBackendConfig
    sae: SaeConfig
    paths: PathsConfig
    vector: VectorConfig
    evaluation: EvaluationConfig
    config_path: str
    router_training: RouterTrainingConfig = field(default_factory=RouterTrainingConfig)
    train_mix: TrainMixConfig = field(default_factory=TrainMixConfig)


def _resolve(base_dir: Path, path_value: str | None) -> str | None:
    if path_value is None:
        return None
    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


def _maybe_load_yaml(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "YAML config requested but PyYAML is not installed. Use JSON or install PyYAML."
            ) from exc
        with path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    return read_json(path)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    payload = _maybe_load_yaml(config_path)
    base_dir = config_path.parent

    paths_payload = payload["paths"]
    trajectory_path = paths_payload.get("trajectory_path")
    if trajectory_path is None:
        vector_path_obj = Path(paths_payload["vector_path"])
        trajectory_path = str(vector_path_obj.with_name(f"{vector_path_obj.stem}_trajectories.jsonl"))
    paths = PathsConfig(
        trajectory_path=_resolve(base_dir, trajectory_path),
        tuning_question_path=_resolve(base_dir, paths_payload["tuning_question_path"]),
        eval_question_path=_resolve(base_dir, paths_payload["eval_question_path"]),
        vector_path=_resolve(base_dir, paths_payload["vector_path"]),
        predictions_path=_resolve(base_dir, paths_payload["predictions_path"]),
        summary_path=_resolve(base_dir, paths_payload["summary_path"]),
        routing_trace_path=_resolve(
            base_dir,
            paths_payload.get(
                "routing_trace_path",
                str(
                    Path(paths_payload["predictions_path"]).with_name(
                        f"{Path(paths_payload['predictions_path']).stem}_routing_trace.jsonl"
                    )
                ),
            ),
        ),
        status_path=_resolve(
            base_dir,
            paths_payload.get(
                "status_path",
                str(
                    Path(paths_payload["summary_path"]).with_name(
                        f"{Path(paths_payload['summary_path']).stem}_status.json"
                    )
                ),
            ),
        ),
        router_artifact_path=_resolve(
            base_dir,
            paths_payload.get(
                "router_artifact_path",
                str(
                    Path(paths_payload["vector_path"]).with_name(
                        f"{Path(paths_payload['vector_path']).stem}_router.json"
                    )
                ),
            ),
        ),
    )

    sae_payload = dict(payload.get("sae", {}))
    sae_payload["path"] = _resolve(base_dir, sae_payload.get("path"))
    sae_payload["paths_by_layer"] = {
        int(layer_index): resolved_path
        for layer_index, resolved_path in (
            (
                int(layer_index),
                _resolve(base_dir, path_value),
            )
            for layer_index, path_value in dict(sae_payload.get("paths_by_layer", {})).items()
        )
        if resolved_path is not None
    }

    train_mix_payload = dict(payload.get("train_mix", {}))
    train_mix_payload["output_all_path"] = _resolve(
        base_dir,
        train_mix_payload.get("output_all_path", "../datasets/train_mix_all.jsonl"),
    )
    train_mix_payload["output_balanced_path"] = _resolve(
        base_dir,
        train_mix_payload.get("output_balanced_path", "../datasets/train_mix_balanced.jsonl"),
    )
    train_mix_payload["output_tuning_path"] = _resolve(
        base_dir,
        train_mix_payload.get("output_tuning_path", "../datasets/train_mix_tuning.jsonl"),
    )
    train_mix_payload["manifest_path"] = _resolve(
        base_dir,
        train_mix_payload.get("manifest_path", "../datasets/train_mix_manifest.json"),
    )
    evaluation_payload = dict(payload.get("evaluation", {}))
    resolved_eval_suites: list[dict[str, Any]] = []
    for index, raw_suite in enumerate(list(evaluation_payload.get("eval_suites", []))):
        if not isinstance(raw_suite, dict):
            raise ValueError(f"evaluation.eval_suites[{index}] must be an object")
        suite_payload = dict(raw_suite)
        suite_path = suite_payload.pop("path", suite_payload.get("question_path"))
        resolved_path = _resolve(base_dir, suite_path)
        if resolved_path is None:
            raise ValueError(f"evaluation.eval_suites[{index}] is missing question_path")
        suite_payload["question_path"] = resolved_path
        resolved_eval_suites.append(suite_payload)
    evaluation_payload["eval_suites"] = resolved_eval_suites

    return ExperimentConfig(
        experiment_name=payload["experiment_name"],
        generator=GeneratorConfig(**payload.get("generator", {})),
        model_backend=ModelBackendConfig(**payload.get("model_backend", {})),
        sae=SaeConfig(**sae_payload),
        paths=paths,
        vector=VectorConfig(**payload.get("vector", {})),
        evaluation=EvaluationConfig(**evaluation_payload),
        router_training=RouterTrainingConfig(**payload.get("router_training", {})),
        train_mix=TrainMixConfig(**train_mix_payload),
        config_path=str(config_path),
    )
