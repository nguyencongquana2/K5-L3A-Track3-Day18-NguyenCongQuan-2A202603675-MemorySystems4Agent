from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _session_facts(self, session: SessionState) -> dict[str, str]:
        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))
        return facts

    def _generate_offline_text(self, session: SessionState, message: str) -> str:
        facts = self._session_facts(session)
        lowered = message.casefold()

        matched: list[str] = []
        if any(k in lowered for k in ("tên", "gọi là")) and "name" in facts:
            matched.append(facts["name"])
        if any(k in lowered for k in ("ở đâu", "sống ở", "đang sống", "sinh sống", "nơi ở", "thành phố")) and "location" in facts:
            matched.append(facts["location"])
        if any(k in lowered for k in ("nghề", "làm gì", "công việc")) and "profession" in facts:
            matched.append(facts["profession"])
        if any(k in lowered for k in ("style", "phong cách", "trả lời")) and "response_style" in facts:
            matched.append(facts["response_style"])
        if any(k in lowered for k in ("quan tâm", "lĩnh vực", "chủ đề", "kỹ thuật")) and "interests" in facts:
            matched.append(facts["interests"])
        if any(k in lowered for k in ("uống", "đồ uống")) and "favorite_drink" in facts:
            matched.append(facts["favorite_drink"])
        if any(k in lowered for k in ("ăn", "món")) and "favorite_food" in facts:
            matched.append(facts["favorite_food"])
        if any(k in lowered for k in ("thú cưng", "nuôi", "mèo", "chó")) and "pet" in facts:
            matched.append(facts["pet"])

        if matched:
            return "Theo cuộc trò chuyện này: " + ", ".join(matched) + "."

        if "?" in message or re.search(r"\b(là gì|ở đâu|tên gì|nghề gì|như thế nào)\b", lowered):
            return "Mình chưa có thông tin đó trong cuộc trò chuyện này."

        return "Mình đã ghi nhận trong phiên hiện tại."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        turn_prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in session.messages)
        reply_text = self._generate_offline_text(session, message)

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        session.prompt_tokens_processed += turn_prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        raise NotImplementedError("Live mode is optional and not enabled.")

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
