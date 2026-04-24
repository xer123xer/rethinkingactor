from __future__ import annotations


SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Follow the user instruction exactly and keep the final answer explicit."
)

TAG_LABEL_GUIDANCE = {
    "problem_understanding": (
        "Use for understanding the problem, question, or statement. "
        "Keyword cues: problem, question, statement, reads, says."
    ),
    "process_planning": (
        "Use for procedural planning. "
        "Keyword cues: let, need, planning, decomposition."
    ),
    "backtracking": (
        "Use for looking back at earlier, previous, or backtracked reasoning. "
        "Keyword cues: earlier, previous, initial, back."
    ),
    "multi_view_verification": (
        "Use for another approach, another viewpoint, or checking with an example. "
        "Keyword cues: another, example, case, approach."
    ),
    "hypothetical_reasoning": (
        "Use for maybe, assume, suppose, or if-style hypothetical reasoning. "
        "Keyword cues: maybe, perhaps, assume, suppose, if."
    ),
}
DEFAULT_TAG_LABELS = list(TAG_LABEL_GUIDANCE)


def _resolved_tag_labels(tag_labels: list[str] | None) -> list[str]:
    resolved = [str(label).strip() for label in (tag_labels or DEFAULT_TAG_LABELS) if str(label).strip()]
    return resolved or list(DEFAULT_TAG_LABELS)


def _tagged_reasoning_instruction(tag_labels: list[str] | None) -> str:
    resolved = _resolved_tag_labels(tag_labels)
    label_lines = []
    for label in resolved:
        description = TAG_LABEL_GUIDANCE.get(label, "Use this tag only for the matching reasoning region.")
        label_lines.append(f"- <{label}>...</{label}>: {description}")
    return (
        "Show the answer step by step.\n"
        "You must mark reasoning spans inline with XML-style tags.\n"
        "Rules:\n"
        "1. Use only the allowed tags listed below.\n"
        "2. Tags may repeat, but must be well-formed and closed.\n"
        "3. Tag only the relevant reasoning spans; untagged connector text is allowed.\n"
        "4. Do not tag the final boxed answer.\n"
        "5. The response must end with a final line containing only \\boxed{answer}.\n"
        "6. End each reasoning step or paragraph with a blank line when possible.\n"
        "7. Do not use Markdown code fences.\n"
        "Allowed tags:\n"
        + "\n".join(label_lines)
    )


MODE_INSTRUCTIONS = {
    "direct": (
        "Answer the following question. "
        "If you show multi-step reasoning, end each major step with a blank line. "
        "Put the final answer on its own last line as \\boxed{answer}."
    ),
}


def build_messages(question: str, mode: str, tag_labels: list[str] | None = None) -> list[dict[str, str]]:
    if mode == "tagged_reasoning":
        instruction = _tagged_reasoning_instruction(tag_labels)
    else:
        instruction = MODE_INSTRUCTIONS.get(mode)
    if instruction is None:
        raise ValueError(f"Unsupported prompt mode: {mode}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{instruction}\n\nQuestion: {question}",
        },
    ]


def render_text_prompt(question: str, mode: str, tag_labels: list[str] | None = None) -> str:
    messages = build_messages(question, mode, tag_labels=tag_labels)
    parts = []
    for message in messages:
        parts.append(f"{message['role'].upper()}: {message['content']}")
    parts.append("ASSISTANT:")
    return "\n\n".join(parts)


def combine_question_and_response(question: str, response: str) -> str:
    return f"Question:\n{question}\n\nResponse:\n{response}"
