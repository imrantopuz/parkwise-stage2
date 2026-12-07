"""Test doubles: a chat model that records the prompts it receives."""
from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class RecordingChatModel(BaseChatModel):
    reply: str = "OK"
    fail: bool = False
    calls: list[list[BaseMessage]] = []

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.calls = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        if self.fail:
            raise ConnectionError("LLM is down")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.reply))])

    @property
    def last_prompt(self) -> str:
        return "\n".join(str(m.content) for m in self.calls[-1]) if self.calls else ""


class RecordingMailer:
    """Collects e-mails instead of sending them."""

    def __init__(self, status: str = "sent"):
        self.sent, self.status = [], status

    def send(self, email) -> str:
        self.sent.append(email)
        return self.status
