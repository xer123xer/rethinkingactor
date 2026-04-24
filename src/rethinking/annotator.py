"""Post-hoc reasoning-behavior annotator for direct-mode trajectories.

采集阶段只让生成器输出 direct-mode 推理 (不带 XML tag);本模块负责在事后
将自然语言文本切出各行为标签的 span。返回结构与 metrics.tagged_span_map 兼容,
便于复用下游的 span 消费代码。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any


SpanDict = dict[str, Any]


class BaseAnnotator(ABC):
    @abstractmethod
    def annotate(self, response: str, tag_labels: list[str]) -> dict[str, list[SpanDict]]:
        """Return {label: [{start, end, text, full_start, full_end}, ...]}."""
        raise NotImplementedError


# 关键词兜底规则,仅用于 mock backend 和 API 失败时的回退。
# 按 tag_labels 顺序决胜,所以把通用词(approach / confirm)放到更专属的 label 下,
# 避免前一个 label 把后一个 label 的决定性关键词吃掉。
MOCK_KEYWORDS: dict[str, list[str]] = {
    "problem_understanding": ["problem", "question", "statement", "reads", "says"],
    "process_planning": ["let", "need", "planning", "decomposition"],
    "backtracking": ["earlier", "previous", "initial", "back"],
    "multi_view_verification": ["another", "example", "case", "approach"],
    "hypothetical_reasoning": ["maybe", "perhaps", "assume", "suppose", "if"],
}


def _keyword_matches(line_lower: str, keyword: str) -> bool:
    keyword_lower = keyword.lower().strip()
    if not keyword_lower:
        return False
    if " " in keyword_lower:
        return keyword_lower in line_lower
    return re.search(rf"\b{re.escape(keyword_lower)}\b", line_lower) is not None


def _line_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if stripped:
            local_start = raw_line.find(stripped)
            start = offset + local_start
            end = start + len(stripped)
            spans.append((start, end, stripped))
        offset += len(raw_line)
    return spans


class MockAnnotator(BaseAnnotator):
    """按关键词规则标注,每行至多归属一个 label(按 tag_labels 顺序决胜)。"""

    def annotate(self, response: str, tag_labels: list[str]) -> dict[str, list[SpanDict]]:
        result: dict[str, list[SpanDict]] = {label: [] for label in tag_labels}
        for start, end, line in _line_spans(response):
            line_lower = line.lower()
            for label in tag_labels:
                keywords = MOCK_KEYWORDS.get(label, [])
                if any(_keyword_matches(line_lower, keyword) for keyword in keywords):
                    result[label].append(
                        {
                            "start": start,
                            "end": end,
                            "text": line,
                            "full_start": start,
                            "full_end": end,
                        }
                    )
                    break
        return result


DEFAULT_DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"


class DeepSeekAnnotator(BaseAnnotator):
    """通过 DeepSeek chat API 对 direct-mode 推理打标签。

    约束模型只返回原文子串,本地用 str.find 定位 char span,避免模型给错位置。
    """

    def __init__(
        self,
        api_key: str,
        *,
        api_base: str | None = None,
        model: str = "deepseek-chat",
        timeout_seconds: int = 60,
        guidance: dict[str, str] | None = None,
        bypass_proxy: bool = False,
    ) -> None:
        self.api_key = api_key
        self.api_base = api_base or DEFAULT_DEEPSEEK_URL
        self.model = model
        self.timeout_seconds = int(timeout_seconds)
        self.guidance = dict(guidance or {})
        self.bypass_proxy = bool(bypass_proxy)

    def _open(self, request: urllib.request.Request):
        if self.bypass_proxy:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(request, timeout=self.timeout_seconds)
        return urllib.request.urlopen(request, timeout=self.timeout_seconds)

    def _build_prompt(self, response: str, tag_labels: list[str]) -> str:
        label_lines = []
        for label in tag_labels:
            description = self.guidance.get(label, "Use this tag only for the matching reasoning regions.")
            label_lines.append(f"- {label}: {description}")
        return (
            "Annotate the reasoning text below with behavior labels.\n"
            "For each span of text that matches one of the categories, return a JSON object with fields "
            "'label' (one of the category names) and 'text' (a verbatim substring of the input, copied "
            "character-for-character, including punctuation and casing). Do NOT paraphrase, do NOT invent text, "
            "do NOT annotate the final boxed answer line. Multiple spans are allowed; leave a label empty if it "
            "does not apply.\n"
            "Return ONLY a JSON array, no prose, no code fences.\n\n"
            "Categories:\n"
            + "\n".join(label_lines)
            + "\n\nReasoning text:\n"
            + response
        )

    def _call(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.api_base,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with self._open(request) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"]).strip()

    @staticmethod
    def _parse_json(text: str) -> list[dict[str, Any]]:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
            stripped = re.sub(r"\s*```\s*$", "", stripped)
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", stripped, re.DOTALL)
            if not match:
                return []
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []
        if not isinstance(parsed, list):
            return []
        return [item for item in parsed if isinstance(item, dict)]

    @staticmethod
    def _locate(text: str, needle: str, occupied: list[tuple[int, int]]) -> int:
        needle = needle.strip()
        if not needle:
            return -1
        cursor = 0
        while True:
            idx = text.find(needle, cursor)
            if idx < 0:
                return -1
            end = idx + len(needle)
            if any(idx < occupied_end and end > occupied_start for occupied_start, occupied_end in occupied):
                cursor = idx + 1
                continue
            return idx

    def annotate(self, response: str, tag_labels: list[str]) -> dict[str, list[SpanDict]]:
        prompt = self._build_prompt(response, tag_labels)
        try:
            raw = self._call(prompt)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"DeepSeek annotation request failed: {exc}") from exc
        items = self._parse_json(raw)
        label_set = set(tag_labels)
        result: dict[str, list[SpanDict]] = {label: [] for label in tag_labels}
        occupied: list[tuple[int, int]] = []
        for item in items:
            label = str(item.get("label", "")).strip()
            span_text = str(item.get("text", "")).strip()
            if label not in label_set or not span_text:
                continue
            start = self._locate(response, span_text, occupied)
            if start < 0:
                continue
            end = start + len(span_text)
            occupied.append((start, end))
            result[label].append(
                {
                    "start": start,
                    "end": end,
                    "text": response[start:end],
                    "full_start": start,
                    "full_end": end,
                }
            )
        return result


def build_annotator(config) -> BaseAnnotator:
    """根据 config.generator 选择 annotator 实现。

    - generator.kind == "mock"            → MockAnnotator
    - 有 DEEPSEEK_API_KEY(或 config 里的 api_key_env)→ DeepSeekAnnotator
    - 否则                                 → MockAnnotator
    """
    from rethinking.prompts import TAG_LABEL_GUIDANCE

    gen = config.generator
    if str(getattr(gen, "kind", "mock")) == "mock":
        return MockAnnotator()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "") or ""
    if not api_key:
        key_env = getattr(gen, "api_key_env", None)
        if key_env == "DEEPSEEK_API_KEY":
            api_key = getattr(gen, "api_key", "") or ""
    if not api_key:
        return MockAnnotator()
    return DeepSeekAnnotator(
        api_key=api_key,
        guidance=dict(TAG_LABEL_GUIDANCE),
        bypass_proxy=bool(getattr(gen, "bypass_proxy", False)),
        timeout_seconds=int(getattr(gen, "timeout_seconds", 60) or 60),
    )
