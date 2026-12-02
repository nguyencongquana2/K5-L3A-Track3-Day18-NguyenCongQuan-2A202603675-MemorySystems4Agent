from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

_PROFILE_LINE_RE = re.compile(r"^- \*\*[^*]+\*\*\s*\(`([^`]+)`\):\s*(.+)$")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent User.md, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_owners: dict[str, str] = {}
        self._thread_aliases: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _resolve_thread_key(self, user_id: str, thread_id: str) -> str:
        owner = self._thread_owners.get(thread_id)
        if owner is None:
            self._thread_owners[thread_id] = user_id
            self._thread_aliases.setdefault(thread_id, [thread_id])
            return thread_id
        if owner == user_id:
            return thread_id
        scoped = f"{user_id}::{thread_id}"
        aliases = self._thread_aliases.setdefault(thread_id, [thread_id])
        if scoped not in aliases:
            aliases.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        keys = self._thread_aliases.get(thread_id, [thread_id])
        return sum(self.thread_tokens.get(k, 0) for k in keys)

    def prompt_token_usage(self, thread_id: str) -> int:
        keys = self._thread_aliases.get(thread_id, [thread_id])
        return sum(self.thread_prompt_tokens.get(k, 0) for k in keys)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_aliases.get(thread_id, [thread_id])
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _parse_profile(self, user_id: str) -> dict[str, str]:
        text = self.profile_store.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = _PROFILE_LINE_RE.match(line.strip())
            if match:
                facts[match.group(1).strip()] = match.group(2).strip()
        return facts

    def _persist_updates(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return
        existing = self._parse_profile(user_id)
        if not existing and not self.profile_store.read_text(user_id).strip():
            lines = [f"# User Profile: {user_id}", ""]
            for key, value in updates.items():
                label = PROFILE_FIELDS.get(key, key)
                lines.append(f"- **{label}** (`{key}`): {value}")
            self.profile_store.write_text(user_id, "\n".join(lines) + "\n")
            return

        for key, value in updates.items():
            label = PROFILE_FIELDS.get(key, key)
            new_line = f"- **{label}** (`{key}`): {value}"
            if key in existing:
                old_line = f"- **{label}** (`{key}`): {existing[key]}"
                if old_line != new_line:
                    self.profile_store.edit_text(user_id, old_line, new_line)
            else:
                current = self.profile_store.read_text(user_id).rstrip()
                updated = f"{current}\n{new_line}\n" if current else f"# User Profile: {user_id}\n\n{new_line}\n"
                self.profile_store.write_text(user_id, updated)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        thread_key = self._resolve_thread_key(user_id, thread_id)

        # 1-2. Extract stable profile facts and persist to User.md
        updates = extract_profile_updates(message)
        self._persist_updates(user_id, updates)

        # 3. Append user message into compact memory
        self.compact_memory.append(thread_key, "user", message)

        # 4. Estimate prompt-context load from User.md + summary + recent messages
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_key)

        # 5. Generate deterministic offline response
        reply_text = self._offline_response(user_id, thread_key, message)

        # 6. Append assistant reply and update token counters
        self.compact_memory.append(thread_key, "assistant", reply_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_key] = self.thread_tokens.get(thread_key, 0) + turn_tokens
        self.thread_prompt_tokens[thread_key] = self.thread_prompt_tokens.get(thread_key, 0) + turn_prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile_text)
        total += estimate_tokens(str(ctx.get("summary", "")))
        for msg in ctx.get("messages", []):  # type: ignore[union-attr]
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self._parse_profile(user_id)
        ctx = self.compact_memory.context(thread_id)
        lowered = message.casefold()

        matched: list[str] = []
        if any(k in lowered for k in ("tên", "gọi là", "là ai")) and "name" in facts:
            matched.append(f"Tên: {facts['name']}")
        if any(k in lowered for k in ("ở đâu", "sống ở", "đang sống", "sinh sống", "nơi ở", "thành phố", "đang ở")) and "location" in facts:
            matched.append(f"Nơi ở hiện tại: {facts['location']}")
        if any(k in lowered for k in ("nghề", "làm gì", "công việc", "làm nghề")) and "profession" in facts:
            matched.append(f"Nghề nghiệp: {facts['profession']}")
        if any(k in lowered for k in ("style", "phong cách", "kiểu trả lời", "trả lời")) and "response_style" in facts:
            matched.append(f"Style trả lời: {facts['response_style']}")
        if any(k in lowered for k in ("quan tâm", "lĩnh vực", "chủ đề", "kỹ thuật")) and "interests" in facts:
            matched.append(f"Quan tâm: {facts['interests']}")
        if any(k in lowered for k in ("uống", "đồ uống")) and "favorite_drink" in facts:
            matched.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if any(k in lowered for k in ("ăn", "món")) and "favorite_food" in facts:
            matched.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if any(k in lowered for k in ("thú cưng", "nuôi", "mèo", "chó", "corgi", "con gì")) and "pet" in facts:
            matched.append(f"Thú cưng: {facts['pet']}")

        if matched:
            return "; ".join(matched) + "."

        if "mô tả" in lowered and facts:
            summary_items = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]
            return "Hồ sơ hiện tại: " + "; ".join(summary_items) + "."

        if "?" in message or re.search(r"\b(là gì|ở đâu|tên gì|nghề gì|như thế nào)\b", lowered):
            summary = str(ctx.get("summary", "")).strip()
            if summary:
                return f"Thông tin từ bộ nhớ tóm tắt: {summary}"
            return "Mình chưa có thông tin đó trong hồ sơ của bạn."

        return "Mình đã cập nhật và ghi nhớ thông tin vào hồ sơ của bạn."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        raise NotImplementedError("Live mode is optional and not enabled.")

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the advanced agent can run with any supported provider.
        """

        raise NotImplementedError
