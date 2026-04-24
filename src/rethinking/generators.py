from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from fractions import Fraction

from rethinking.config import GeneratorConfig, ModelBackendConfig
from rethinking.prompts import DEFAULT_TAG_LABELS, build_messages
from rethinking.schemas import QuestionRecord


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


def _resolved_tag_labels(question: QuestionRecord) -> list[str]:
    raw = question.metadata.get("tag_labels", DEFAULT_TAG_LABELS)
    labels = [str(label).strip() for label in raw if str(label).strip()]
    return labels or list(DEFAULT_TAG_LABELS)


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, question: QuestionRecord, mode: str, sampling_params: dict | None = None) -> str:
        raise NotImplementedError


class MockGenerator(BaseGenerator):
    def _direct_sample(self, question: QuestionRecord, sampling_params: dict | None = None) -> str:
        gold = question.gold_answer
        wrong = _wrong_answer(gold)
        hard = _is_reasoning_bucket(question.task_bucket)
        params = sampling_params or {}
        sample_index = int(params.get("sample_index", 0))
        variant = sample_index % 4

        def _boxed(answer: str) -> str:
            return f"\\boxed{{{answer}}}"

        if not hard:
            # 简单题也塞两行推理,保证 MockAnnotator 至少能标出一段 span + 有未覆盖区间做 negative
            return (
                "Step 1: Let me check the arithmetic carefully.\n"
                "Step 2: 2 + 2 = 4 by addition.\n"
                f"{_boxed(gold)}"
            )

        reasoning = (
            "Step 1: Read and understand the problem statement carefully.\n"
            "Step 2: Let the unknown be x and plan the needed approach.\n"
            "Step 3: Compute 2 + 3 = 5 as an intermediate calculation.\n"
            "Wait, looking back at the previous line, recheck the total.\n"
            "Check: verify with another approach before finalizing.\n"
            "Suppose the quantity were slightly different to confirm the assumption.\n"
        )
        final = gold if variant in (0, 3) else wrong
        return reasoning + _boxed(final)

    def _tagged_reasoning_sample(self, question: QuestionRecord) -> str:
        labels = _resolved_tag_labels(question)
        snippets = {
            "problem_understanding": "This problem asks about the statement and what the question is requesting.",
            "process_planning": "Let the unknown be x and plan the needed steps before computing.",
            "backtracking": "Looking back at the previous line, the earlier arithmetic needs to be corrected.",
            "multi_view_verification": "Another approach is to test an example and verify the result from a second angle.",
            "hypothetical_reasoning": "Suppose the key quantity were slightly different; maybe that assumption clarifies the structure.",
        }
        parts = ["I will keep some connector text untagged so the response is still natural."]
        for label in labels:
            snippet = snippets.get(label, f"This span is tagged as {label}.")
            parts.append(f"<{label}>{snippet}</{label}>")
            parts.append("This nearby sentence is intentionally left untagged as context.")
        parts.append(f"\\boxed{{{question.gold_answer}}}")
        return "\n".join(parts)

    def generate(self, question: QuestionRecord, mode: str, sampling_params: dict | None = None) -> str:
        if mode == "direct":
            return self._direct_sample(question, sampling_params)
        if mode == "tagged_reasoning":
            return self._tagged_reasoning_sample(question)
        raise ValueError(f"Unsupported generation mode: {mode}")


class OpenAICompatibleGenerator(BaseGenerator):
    def __init__(self, config: GeneratorConfig) -> None:
        if not config.api_base or not config.model:
            raise ValueError("openai_compatible generator requires api_base and model")
        if not config.api_key and not config.api_key_env:
            raise ValueError("openai_compatible generator requires either api_key or api_key_env")
        self.api_base = config.api_base
        self.api_key = config.api_key
        self.api_key_env = config.api_key_env
        self.bypass_proxy = config.bypass_proxy
        self.model = config.model
        self.timeout_seconds = config.timeout_seconds
        self.max_new_tokens = config.max_new_tokens

    def _open(self, request: urllib.request.Request):
        if self.bypass_proxy:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(request, timeout=self.timeout_seconds)
        return urllib.request.urlopen(request, timeout=self.timeout_seconds)

    def generate(self, question: QuestionRecord, mode: str, sampling_params: dict | None = None) -> str:
        api_key = self.api_key
        if api_key is None and self.api_key_env:
            api_key = os.environ.get(self.api_key_env)
        if not api_key:
            if self.api_key_env:
                raise RuntimeError(f"Environment variable {self.api_key_env} is not set")
            raise RuntimeError("No API key configured for openai_compatible generator")
        params = sampling_params or {}
        payload = {
            "model": self.model,
            "messages": build_messages(
                question.question,
                mode,
                tag_labels=question.metadata.get("tag_labels"),
            ),
            "temperature": params.get("temperature", 0.2),
            "top_p": params.get("top_p", 1.0),
            "max_tokens": int(params.get("max_new_tokens", self.max_new_tokens)),
        }
        if "seed" in params:
            payload["seed"] = params["seed"]
        request = urllib.request.Request(
            self.api_base,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with self._open(request) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API request failed: {detail}") from exc
        except urllib.error.URLError as exc:  # pragma: no cover
            raise RuntimeError(f"API request failed: {exc}") from exc
        try:
            return body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover
            raise RuntimeError(f"Unexpected API response: {body}") from exc


class DeepSeekChatGenerator(OpenAICompatibleGenerator):
    def __init__(self, config: GeneratorConfig) -> None:
        deepseek_config = GeneratorConfig(
            kind="openai_compatible",
            model=config.model or "deepseek-chat",
            api_base=config.api_base or "https://api.deepseek.com/v1/chat/completions",
            api_key=config.api_key,
            api_key_env=config.api_key_env or "DEEPSEEK_API_KEY",
            bypass_proxy=config.bypass_proxy,
            timeout_seconds=config.timeout_seconds,
            samples_per_question=config.samples_per_question,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            seed=config.seed,
            response_mode=config.response_mode,
        )
        super().__init__(deepseek_config)


class TransformersGenerator(BaseGenerator):
    def __init__(self, config: GeneratorConfig) -> None:
        if not config.model:
            raise ValueError("transformers generator requires model (model path)")
        import importlib

        from rethinking.model_backends import TransformersModelBackend

        torch = importlib.import_module("torch")
        backend_config = ModelBackendConfig(
            kind="transformers",
            model_name=config.model,
            device="cuda" if bool(torch.cuda.is_available()) else "cpu",
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
        )
        self._backend = TransformersModelBackend(backend_config)

    def generate(self, question: QuestionRecord, mode: str, sampling_params: dict | None = None) -> str:
        return self._backend.generate_response(question, mode, injection=None, generation_options=sampling_params)


def build_generator(config: GeneratorConfig) -> BaseGenerator:
    if config.kind == "mock":
        return MockGenerator()
    if config.kind == "deepseek_chat":
        return DeepSeekChatGenerator(config)
    if config.kind == "openai_compatible":
        return OpenAICompatibleGenerator(config)
    if config.kind == "transformers":
        return TransformersGenerator(config)
    raise ValueError(f"Unsupported generator kind: {config.kind}")
