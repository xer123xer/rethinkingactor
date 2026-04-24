from __future__ import annotations

import importlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from rethinking.config import ModelBackendConfig
from rethinking.dispatcher_lm import ensure_dispatcher_runtime
from rethinking.metrics import response_features
from rethinking.prompts import build_messages, render_text_prompt
from rethinking.schemas import QuestionRecord
from rethinking.vector_math import l2_norm


def _parse_numeric(text: str) -> float | None:
    try:
        if "/" in text and text.count("/") == 1 and "." not in text:
            return float(Fraction(text))
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def _wrong_answer(gold: str) -> str:
    numeric = _parse_numeric(gold)
    if numeric is not None:
        if abs(numeric - round(numeric)) < 1e-6:
            return str(int(round(numeric + 1)))
        return str(numeric + 1.0)
    if gold.lower() == "purple":
        return "blue"
    return f"not {gold}"


def _is_reasoning_bucket(task_bucket: str) -> bool:
    return task_bucket != "easy/direct"


@dataclass
class InjectionSpec:
    vector: list[float]
    alpha: float
    name: str
    token_policy: str = "last_token"
    hook_module: str | None = None
    candidates: list[dict[str, Any]] | None = None
    routing_top_n: int = 1
    learned_router: dict[str, Any] | None = None
    trace_events: list[dict[str, Any]] | None = None


def _injection_nominal_strength(injection: InjectionSpec | None) -> float:
    if injection is None:
        return 0.0
    if injection.candidates:
        return max((l2_norm(candidate.get("vector", [])) for candidate in injection.candidates), default=0.0) * float(injection.alpha)
    return l2_norm(injection.vector) * float(injection.alpha)


def _candidate_payloads(probe, injection: InjectionSpec, torch_module) -> list[dict[str, Any]]:
    if not injection.candidates:
        return []
    probe_norm = float(probe.norm().item())
    if probe_norm <= 0.0:
        return []
    payloads: list[dict[str, Any]] = []
    for candidate in injection.candidates:
        vector = torch_module.tensor(candidate.get("vector", []), device=probe.device, dtype=probe.dtype)
        vector_norm = float(vector.norm().item())
        if vector_norm <= 0.0:
            continue
        score = float((probe * vector).sum().item()) / (probe_norm * vector_norm)
        payloads.append(
            {
                "name": str(candidate.get("name", candidate.get("behavior_label", "candidate"))),
                "behavior_label": candidate.get("behavior_label"),
                "score": score,
                "vector": vector,
            }
        )
    return payloads


def _resolve_injection_update(tensor, injection: InjectionSpec, torch_module, *, context_text: str | None = None):
    if injection.candidates:
        if injection.learned_router is None or str(injection.learned_router.get("type", "")) != "dispatcher_lm_policy":
            raise ValueError("Dynamic step-boundary injection requires a dispatcher_lm_policy artifact.")
        payloads = _candidate_payloads(tensor[:, -1, :].mean(dim=0), injection, torch_module)
        runtime = injection.learned_router.get("__dispatcher_online_runtime__")
        if runtime is None:
            runtime = ensure_dispatcher_runtime(injection.learned_router)
        return runtime.resolve_update(payloads, context_text=context_text, top_n=max(1, int(injection.routing_top_n)))
    update = torch_module.tensor(injection.vector, device=tensor.device, dtype=tensor.dtype)
    return update * float(injection.alpha), None


_STEP_BOUNDARY_LINE_RE = re.compile(
    r"^(?:"
    r"step\s*\d+\s*:|"
    r"check\s*:|"
    r"wait\s*:|"
    r"hold on\s*:|"
    r"finally\s*:|"
    r"final answer\s*:|"
    r"verification\s*:|"
    r"another approach\b|"
    r"another method\b|"
    r"alternatively\b"
    r")",
    re.IGNORECASE,
)
_BOXED_LINE_RE = re.compile(r"^\\boxed\{.+\}$")


def step_boundary_signal(text: str) -> tuple[str, str] | None:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized:
        return None
    if normalized.endswith("\n\n"):
        return "double_newline", ""
    if normalized.endswith("\n"):
        completed_lines = [line.strip() for line in normalized.split("\n")[:-1] if line.strip()]
        if not completed_lines:
            return None
        line = completed_lines[-1]
        if _STEP_BOUNDARY_LINE_RE.match(line):
            return "line_marker", line
        if _BOXED_LINE_RE.fullmatch(line):
            return "boxed_line", line
    return None

class _StepBoundaryInjector:
    def __init__(self, injection: InjectionSpec, tokenizer, torch_module) -> None:
        self._injection = injection
        self._tokenizer = tokenizer
        self._torch = torch_module
        self._double_nl_ids = tokenizer.encode("\n\n", add_special_tokens=False)
        self._single_nl_ids = tokenizer.encode("\n", add_special_tokens=False)
        self._double_nl_token = self._double_nl_ids[0] if len(self._double_nl_ids) == 1 else None
        self._single_nl_token = self._single_nl_ids[0] if len(self._single_nl_ids) == 1 else None
        self.reset(None)

    def reset(self, _prompt_ids) -> None:
        self._is_prefill = True
        self._inject_now = False
        self._pending_inject = False
        self._prev_was_nl = False
        self._step_index = 0
        self._generated_token_ids: list[int] = []
        self._current_context_text = ""
        self._last_boundary_signature: tuple[str, str, int] | None = None

    def pre_hook(self, _module, args, kwargs) -> None:
        input_ids = kwargs.get("input_ids") if kwargs else None
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            self._inject_now = False
            return
        if self._is_prefill:
            self._is_prefill = False
            self._inject_now = False
            self._pending_inject = False
            return
        last_token = int(input_ids[0, -1].item())
        self._generated_token_ids.append(last_token)
        token_text = self._tokenizer.decode([last_token], skip_special_tokens=False)
        # 增量维护已生成文本,避免每步 O(n) decode 整个列表造成 O(n^2)。
        self._current_context_text += token_text

        # 延迟一步注入:上一轮检测到 boundary 时把 pending 置 True,
        # 本轮(即 boundary 后的首个内容 token)才真正触发 inject_now。
        inject_this_step = self._pending_inject
        self._pending_inject = False

        signal = step_boundary_signal(self._current_context_text)
        if signal is None and self._double_nl_token is not None and (
            last_token == self._double_nl_token or "\n\n" in token_text
        ):
            signal = ("double_newline_token", "")
        if signal is None:
            current_is_nl = last_token == self._single_nl_token or token_text == "\n"
            if current_is_nl and self._prev_was_nl:
                signal = ("double_newline_fallback", "")
            self._prev_was_nl = current_is_nl
        else:
            current_is_nl = last_token == self._single_nl_token or token_text == "\n"
            self._prev_was_nl = current_is_nl
        signature = None if signal is None else (signal[0], signal[1], len(self._current_context_text))
        if signature is not None and signature != self._last_boundary_signature:
            self._pending_inject = True
            self._last_boundary_signature = signature

        self._inject_now = inject_this_step

    def layer_hook(self, _module, _inputs, output):
        if not self._inject_now:
            return output

        def _apply(tensor):
            update, route_info = _resolve_injection_update(
                tensor,
                self._injection,
                self._torch,
                context_text=self._current_context_text,
            )
            trace_row = dict(route_info or {})
            trace_row.setdefault("selected", [])
            trace_row.setdefault("candidate_scores", [])
            trace_row["step_index"] = self._step_index
            trace_row["applied"] = update is not None
            if self._injection.trace_events is not None:
                self._injection.trace_events.append(trace_row)
            self._step_index += 1
            if update is None:
                return tensor
            result = tensor.clone()
            result[:, -1, :] = result[:, -1, :] + update.view(1, -1)
            return result

        if isinstance(output, tuple) and output:
            return (_apply(output[0]), *output[1:])
        if hasattr(output, "last_hidden_state"):
            output.last_hidden_state = _apply(output.last_hidden_state)
            return output
        if hasattr(output, "shape"):
            return _apply(output)
        return output


class BaseModelBackend(ABC):
    hidden_size: int

    @abstractmethod
    def hidden_state_for_text(
        self,
        text: str,
        layer_index: int,
        anchor_strategy: str,
        prompt_text: str | None = None,
        token_span_policy: str | None = None,
        char_span: tuple[int, int] | None = None,
    ) -> list[float]:
        raise NotImplementedError

    def token_hidden_states_for_text_span(
        self,
        text: str,
        layer_index: int,
        anchor_strategy: str,
        prompt_text: str | None = None,
        token_span_policy: str | None = None,
        char_span: tuple[int, int] | None = None,
    ) -> list[list[float]]:
        return [
            self.hidden_state_for_text(
                text,
                layer_index=layer_index,
                anchor_strategy=anchor_strategy,
                prompt_text=prompt_text,
                token_span_policy=token_span_policy,
                char_span=char_span,
            )
        ]

    @abstractmethod
    def generate_response(
        self,
        question: QuestionRecord,
        mode: str,
        injection: InjectionSpec | None = None,
        generation_options: dict[str, Any] | None = None,
    ) -> str:
        raise NotImplementedError


class MockModelBackend(BaseModelBackend):
    hidden_size = 16

    def __init__(self, config: ModelBackendConfig) -> None:
        self.config = config

    def hidden_state_for_text(
        self,
        text: str,
        layer_index: int,
        anchor_strategy: str,
        prompt_text: str | None = None,
        token_span_policy: str | None = None,
        char_span: tuple[int, int] | None = None,
    ) -> list[float]:
        if char_span is not None:
            start, end = char_span
            text = text[max(0, start):max(max(0, start), end)]
        features = response_features(text)
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        hidden = [0.0 for _ in range(self.hidden_size)]
        hidden[0] = float(features["step_count"])
        hidden[1] = float(features["verification_hits"])
        hidden[2] = float(features["self_correction_hits"])
        hidden[3] = float(features["output_length_words"]) / 20.0
        hidden[4] = 1.0 if features["cot_presence"] else 0.0
        hidden[5] = 1.0 if features["has_final_answer"] else 0.0
        hidden[6] = len(numbers) / 4.0
        policy = token_span_policy or anchor_strategy
        hidden[7] = 1.0 if policy in {"mean", "full_mean"} else 0.0
        if policy == "early_decode":
            hidden[0] += 0.25
        elif policy == "early_plus_mid":
            hidden[0] += 0.5
        elif policy == "span_mean":
            hidden[1] += 0.5
        for index, token in enumerate(tokens[:8]):
            hidden[8 + index] += (sum(ord(char) for char in token) % 23) / 23.0
        token_count = max(len(tokens), 1)
        for index in range(8, self.hidden_size):
            hidden[index] /= token_count
        hidden[layer_index % self.hidden_size] += 0.01
        return hidden

    def token_hidden_states_for_text_span(
        self,
        text: str,
        layer_index: int,
        anchor_strategy: str,
        prompt_text: str | None = None,
        token_span_policy: str | None = None,
        char_span: tuple[int, int] | None = None,
    ) -> list[list[float]]:
        if char_span is None:
            return [self.hidden_state_for_text(text, layer_index, anchor_strategy, prompt_text, token_span_policy)]
        start, end = char_span
        start = max(0, start)
        end = max(start, end)
        snippet = text[start:end]
        rows = [
            self.hidden_state_for_text(
                text,
                layer_index=layer_index,
                anchor_strategy=anchor_strategy,
                prompt_text=prompt_text,
                token_span_policy=token_span_policy,
                char_span=(start + match.start(), start + match.end()),
            )
            for match in re.finditer(r"\S+", snippet)
        ]
        return rows or [
            self.hidden_state_for_text(
                text,
                layer_index=layer_index,
                anchor_strategy=anchor_strategy,
                prompt_text=prompt_text,
                token_span_policy=token_span_policy,
                char_span=char_span,
            )
        ]

    def generate_response(
        self,
        question: QuestionRecord,
        mode: str,
        injection: InjectionSpec | None = None,
        generation_options: dict[str, Any] | None = None,
    ) -> str:
        hard = _is_reasoning_bucket(question.task_bucket)
        gold = question.gold_answer
        wrong = _wrong_answer(gold)
        injection_strength = _injection_nominal_strength(injection)

        def _boxed(answer_text: str) -> str:
            return f"\\boxed{{{answer_text}}}"

        if injection is not None and injection.token_policy == "step_boundary" and injection.candidates:
            probe = self.hidden_state_for_text(
                question.question,
                layer_index=int(self.config.layer_index),
                anchor_strategy="last_token",
            )
            probe_norm = max(l2_norm(probe), 1e-6)
            payloads: list[dict[str, Any]] = []
            for candidate in injection.candidates:
                vector = list(candidate.get("vector", []))
                vector_norm = max(l2_norm(vector), 1e-6)
                score = 0.0 if vector_norm <= 1e-6 else sum(left * right for left, right in zip(probe, vector)) / (probe_norm * vector_norm)
                payloads.append(
                    {
                        "name": str(candidate.get("name", candidate.get("behavior_label", "candidate"))),
                        "behavior_label": candidate.get("behavior_label"),
                        "score": float(score),
                        "vector": list(vector),
                    }
                )
            runtime = injection.learned_router.get("__dispatcher_online_runtime__") if injection.learned_router else None
            if runtime is None:
                if injection.learned_router is None:
                    raise ValueError("Dynamic mock injection requires a dispatcher_lm_policy artifact.")
                runtime = ensure_dispatcher_runtime(injection.learned_router)
            update, route_info = runtime.resolve_update(
                payloads,
                context_text=question.question,
                top_n=max(1, int(injection.routing_top_n)),
            )
            injection_strength = l2_norm(update.detach().cpu().tolist()) if update is not None else 0.0
            if injection.trace_events is not None:
                trace_row = dict(route_info or {})
                trace_row.setdefault("selected", [])
                trace_row.setdefault("candidate_scores", payloads)
                trace_row.update({"step_index": 0, "applied": update is not None})
                injection.trace_events.append(trace_row)

        if mode != "direct":
            raise ValueError(f"Unsupported generation mode for model backend: {mode}")
        if hard and injection_strength >= 0.2:
            return (
                "Step 1: Work through the problem in order.\n"
                "Step 2: Keep track of intermediate quantities.\n"
                "Check: confirm the final result before answering.\n"
                f"{_boxed(gold)}"
            )
        answer = gold if not hard else wrong
        return _boxed(answer)


class TransformersModelBackend(BaseModelBackend):
    def __init__(self, config: ModelBackendConfig) -> None:
        self.config = config
        self._torch = None
        self._tokenizer = None
        self._model = None
        self.hidden_size = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Transformers backend requires torch and transformers. Run scripts/install_real_backends.sh first."
            ) from exc
        self._torch = torch
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(self.config.model_name)
        self._model = transformers.AutoModelForCausalLM.from_pretrained(self.config.model_name)
        self._model.to(self.config.device)
        self._model.eval()
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        self.hidden_size = int(self._model.config.hidden_size)

    def _resolve_module(self, module_path: str):
        self._ensure_loaded()
        current = self._model
        assert current is not None
        for part in module_path.split("."):
            current = current[int(part)] if part.isdigit() else getattr(current, part)
        return current

    def _render_prompt(self, question: QuestionRecord, mode: str) -> str:
        self._ensure_loaded()
        assert self._tokenizer is not None
        messages = build_messages(question.question, mode, tag_labels=question.metadata.get("tag_labels"))
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return render_text_prompt(question.question, mode, tag_labels=question.metadata.get("tag_labels"))

    def _inject_tensor(self, tensor, injection: InjectionSpec):
        assert self._torch is not None
        update, route_info = _resolve_injection_update(tensor, injection, self._torch)
        if injection.trace_events is not None and route_info is not None:
            injection.trace_events.append(route_info)
        if update is None:
            return tensor
        if update.shape[-1] != tensor.shape[-1]:
            raise ValueError("Injection vector hidden size does not match model hidden size")
        if injection.token_policy == "all_tokens":
            return tensor + update.view(1, 1, -1)
        injected = tensor.clone()
        injected[:, -1, :] = injected[:, -1, :] + update.view(1, -1)
        return injected

    def _build_hook(self, injection: InjectionSpec):
        def hook(_module, _inputs, output):
            if hasattr(output, "last_hidden_state"):
                output.last_hidden_state = self._inject_tensor(output.last_hidden_state, injection)
                return output
            if isinstance(output, tuple) and output:
                first = output[0]
                if hasattr(first, "shape"):
                    return (self._inject_tensor(first, injection), *output[1:])
            if hasattr(output, "shape"):
                return self._inject_tensor(output, injection)
            return output
        return hook

    def _response_hidden_vector(self, hidden_states, prompt_len: int, anchor_strategy: str, token_span_policy: str | None, token_span: tuple[int, int] | None = None):
        assert self._torch is not None
        sequence = hidden_states[0]
        response_states = sequence[prompt_len:, :] if prompt_len < sequence.shape[0] else sequence[-1:, :]
        if response_states.shape[0] == 0:
            response_states = sequence[-1:, :]
        policy = token_span_policy or ("response_mean" if anchor_strategy == "response_mean" else "last_token")
        if token_span is not None:
            token_start, token_end = token_span
            token_start = max(0, min(token_start, sequence.shape[0] - 1))
            token_end = max(token_start + 1, min(token_end, sequence.shape[0]))
            return sequence[token_start:token_end, :].mean(dim=0)
        if policy == "full_mean":
            return sequence.mean(dim=0)
        if policy == "response_mean":
            return response_states.mean(dim=0)
        return response_states[-1, :]

    def hidden_state_for_text(self, text: str, layer_index: int, anchor_strategy: str, prompt_text: str | None = None, token_span_policy: str | None = None, char_span: tuple[int, int] | None = None) -> list[float]:
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None and self._torch is not None
        # 采集阶段 prompt_text = question(或 question + 指令 prompt),把它拼在 response 前一起 forward,
        # 让 hidden state 条件在 prompt 上,与推理时注入位置的分布对齐。
        prompt_chars = len(prompt_text) if prompt_text else 0
        combined = (prompt_text or "") + text
        encoded_with_offsets = self._tokenizer(
            combined,
            return_tensors="pt",
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offset_mapping = encoded_with_offsets.pop("offset_mapping")[0].tolist()
        encoded = {key: value.to(self.config.device) for key, value in encoded_with_offsets.items()}
        # prompt 部分的 token 数:用统一 offset_mapping 反推,避免 BPE 边界重分词导致的误差。
        if prompt_chars > 0:
            prompt_len = next(
                (index for index, (start, _end) in enumerate(offset_mapping) if start >= prompt_chars),
                len(offset_mapping),
            )
        else:
            prompt_len = 0
        token_span = None
        if char_span is not None:
            span_start, span_end = char_span
            # char_span 是相对 `text` 的坐标,转到 combined 坐标系。
            span_start += prompt_chars
            span_end += prompt_chars
            token_indices = [index for index, (start, end) in enumerate(offset_mapping) if end > span_start and start < span_end]
            if token_indices:
                token_span = (token_indices[0], token_indices[-1] + 1)
        with self._torch.no_grad():
            outputs = self._model(**encoded, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states[layer_index + 1]
        vector = self._response_hidden_vector(hidden_states, prompt_len, anchor_strategy, token_span_policy, token_span=token_span)
        return vector.detach().cpu().tolist()

    def token_hidden_states_for_text_span(self, text: str, layer_index: int, anchor_strategy: str, prompt_text: str | None = None, token_span_policy: str | None = None, char_span: tuple[int, int] | None = None) -> list[list[float]]:
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None and self._torch is not None
        prompt_chars = len(prompt_text) if prompt_text else 0
        combined = (prompt_text or "") + text
        encoded_with_offsets = self._tokenizer(
            combined,
            return_tensors="pt",
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offset_mapping = encoded_with_offsets.pop("offset_mapping")[0].tolist()
        encoded = {key: value.to(self.config.device) for key, value in encoded_with_offsets.items()}
        if prompt_chars > 0:
            prompt_len = next(
                (index for index, (start, _end) in enumerate(offset_mapping) if start >= prompt_chars),
                len(offset_mapping),
            )
        else:
            prompt_len = 0
        token_span = None
        if char_span is not None:
            span_start, span_end = char_span
            span_start += prompt_chars
            span_end += prompt_chars
            token_indices = [index for index, (start, end) in enumerate(offset_mapping) if end > span_start and start < span_end]
            if token_indices:
                token_span = (token_indices[0], token_indices[-1] + 1)
        with self._torch.no_grad():
            outputs = self._model(**encoded, output_hidden_states=True, return_dict=True)
        sequence = outputs.hidden_states[layer_index + 1][0]
        if token_span is not None:
            token_start, token_end = token_span
            token_start = max(0, min(token_start, sequence.shape[0] - 1))
            token_end = max(token_start + 1, min(token_end, sequence.shape[0]))
            rows = sequence[token_start:token_end, :]
        else:
            rows = sequence[prompt_len:, :] if prompt_len < sequence.shape[0] else sequence[-1:, :]
            if rows.shape[0] == 0:
                rows = sequence[-1:, :]
        return rows.detach().cpu().tolist()

    def generate_response(self, question: QuestionRecord, mode: str, injection: InjectionSpec | None = None, generation_options: dict[str, Any] | None = None) -> str:
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None and self._torch is not None
        prompt = self._render_prompt(question, mode)
        encoded = {key: value.to(self.config.device) for key, value in self._tokenizer(prompt, return_tensors="pt").items()}
        options = dict(generation_options or {})
        hook_handles: list[Any] = []
        if injection is not None:
            module_path = injection.hook_module or self.config.hook_module
            if not module_path:
                raise ValueError("Transformers backend requires hook_module for injection")
            module = self._resolve_module(module_path)
            if injection.token_policy == "step_boundary":
                injector = _StepBoundaryInjector(injection, self._tokenizer, self._torch)
                injector.reset(encoded["input_ids"])
                try:
                    pre_handle = self._model.register_forward_pre_hook(injector.pre_hook, with_kwargs=True)
                except TypeError:
                    def _compat_pre_hook(mod, args, injector=injector):
                        injector.pre_hook(mod, args, {})
                    pre_handle = self._model.register_forward_pre_hook(_compat_pre_hook)
                layer_handle = module.register_forward_hook(injector.layer_hook)
                hook_handles = [pre_handle, layer_handle]
            else:
                hook_handles = [module.register_forward_hook(self._build_hook(injection))]
        temperature = float(options.get("temperature", self.config.temperature))
        top_p = float(options.get("top_p", 1.0))
        max_new_tokens = int(options.get("max_new_tokens", self.config.max_new_tokens))
        do_sample = bool(options.get("do_sample", temperature > 0.0 or top_p < 1.0))
        if "seed" in options:
            seed = int(options["seed"])
            self._torch.manual_seed(seed)
            if hasattr(self._torch, "cuda") and self._torch.cuda.is_available():
                self._torch.cuda.manual_seed_all(seed)
        generate_kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = max(temperature, 1e-5)
            generate_kwargs["top_p"] = min(max(top_p, 1e-5), 1.0)
        try:
            with self._torch.no_grad():
                generated = self._model.generate(**generate_kwargs)
        finally:
            for handle in hook_handles:
                handle.remove()
        prompt_length = encoded["input_ids"].shape[1]
        continuation = generated[0][prompt_length:]
        return self._tokenizer.decode(continuation, skip_special_tokens=True).strip()


def build_model_backend(config: ModelBackendConfig) -> BaseModelBackend:
    if config.kind == "mock":
        return MockModelBackend(config)
    if config.kind == "transformers":
        return TransformersModelBackend(config)
    raise ValueError(f"Unsupported model backend kind: {config.kind}")
