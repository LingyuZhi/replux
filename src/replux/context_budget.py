"""Estimate the model input in tokens, including message framing."""

from base64 import b64decode
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
import json

from PIL import Image
from pydantic import BaseModel


TEXT_BYTES_PER_TOKEN = 3


def text_tokens(text: str) -> int:
    return (len(text.encode("utf-8")) + TEXT_BYTES_PER_TOKEN - 1) // TEXT_BYTES_PER_TOKEN


def json_tokens(value: object) -> int:
    return text_tokens(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def message_tokens(item: object) -> int:
    if isinstance(item, BaseModel):
        item = item.model_dump(exclude_unset=True)
    assert isinstance(item, dict)
    kind = item.get("type")
    if kind in ("image", "input_image"):
        data = item["source"]["data"] if kind == "image" else item["image_url"].partition(",")[2]
        # Charge one token per 32 x 32 patch of the resized model input.
        with Image.open(BytesIO(b64decode(data))) as image:
            return ((image.width + 31) // 32) * ((image.height + 31) // 32)

    # Count native framing separately from unescaped text. Tool arguments
    # supplied as objects stay intact, even if they contain a "signature" key.
    envelope = dict(item)
    tokens = 0
    for key, value in item.items():
        if key in ("signature", "encrypted_content") or (kind == "redacted_thinking" and key == "data"):
            del envelope[key]
        elif isinstance(value, list) and key in ("content", "output", "summary"):
            tokens += sum(message_tokens(part) for part in value)
            envelope[key] = []
        elif isinstance(value, str) and key in ("content", "output", "text", "thinking", "refusal", "arguments"):
            tokens += text_tokens(value)
            envelope[key] = ""
    return tokens + json_tokens(envelope)


@dataclass(frozen=True)
class RequestInput:
    """Native decision input, with its reported token count when available."""

    model: str
    system_prompt: str | None
    tools: Sequence[object]
    context: Sequence[object]
    input_tokens: int | None = None

    def estimate(self, previous: "RequestInput | None") -> int:
        if (
            previous is not None and previous.input_tokens is not None
            and self.model == previous.model and self.system_prompt == previous.system_prompt
            and self.tools == previous.tools and self.context[:len(previous.context)] == previous.context
        ):
            suffix = self.context[len(previous.context):]
            return previous.input_tokens + sum(message_tokens(item) for item in suffix)
        tokens = text_tokens(self.system_prompt or "")
        if self.tools:
            tokens += json_tokens(self.tools)
        return tokens + sum(message_tokens(item) for item in self.context)


@dataclass(frozen=True)
class ContextBudget:
    input_tokens: int
    context_window: int

    @property
    def should_compact(self) -> bool:
        return self.input_tokens >= self.context_window * 4 // 5

    @property
    def feedback(self) -> str:
        return f"<context-budget>Context ~{self.input_tokens} / {self.context_window} tokens</context-budget>"

    @classmethod
    def including_feedback(cls, tokens: int, window: int) -> "ContextBudget":
        # Account for the new message itself, including changes in digit count.
        budget = cls(tokens, window)
        while True:
            total = tokens + message_tokens({"role": "user", "content": budget.feedback})
            if total == budget.input_tokens:
                return budget
            budget = cls(total, window)
