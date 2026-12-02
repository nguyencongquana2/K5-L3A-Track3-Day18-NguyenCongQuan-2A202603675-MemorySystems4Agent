from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_QUESTION_END_RE = re.compile(r"\?\s*$")
_QUESTION_PHRASE_RE = re.compile(
    r"\b(phải không|đúng không|hay không|là gì|tên gì|ở đâu|nghề gì|làm gì|thích gì|nuôi gì|con gì|bao nhiêu|như thế nào)\b",
    re.IGNORECASE,
)
_REQUEST_META_RE = re.compile(
    r"\b(nhắc lại|cho mình biết|cho biết|bạn biết|có biết|hỏi lại|thử nhớ|đừng quên|kể lại)\b",
    re.IGNORECASE,
)
_INVALID_VALUE_RE = re.compile(
    r"^(của mình|của bạn|là gì|gì|nào|con gì|đó|này|vậy|sao|thế nào|đúng việc.*|chính.*|và .*)$",
    re.IGNORECASE,
)
_YES_NO_QUESTION_RE = re.compile(r"\bcó\b.+\bkhông\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"\b(không còn|không phải|không sống|không ở|chưa từng|đã nghỉ|trước đây|ngày trước|từng làm|từng ở)\b",
    re.IGNORECASE,
)
_NOISE_LOCATION_RE = re.compile(
    r"\b(đi họp|công tác|du lịch|ghé qua|tạm thời|chỉ là nơi|không sống ở đó|không ở đó)\b",
    re.IGNORECASE,
)
_JOKE_RE = re.compile(r"\b(câu đùa|nói đùa|đùa thôi|giỡn)\b", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized text length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        raw = user_id.strip()
        if not raw or raw in {".", ".."}:
            raise ValueError("user_id must not be empty or relative")
        if any(sep in raw for sep in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_USER_RE.fullmatch(raw):
            folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = (root_resolved / folder / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir: {target}")
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read().replace("\r\n", "\n")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        text = self.read_text(user_id)
        if search_text not in text:
            return False
        updated = text.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


def _is_question(sentence: str) -> bool:
    if _QUESTION_END_RE.search(sentence):
        return True
    if _QUESTION_PHRASE_RE.search(sentence):
        return True
    if _YES_NO_QUESTION_RE.search(sentence):
        return True
    if _REQUEST_META_RE.search(sentence):
        return True
    return False


def _clean_value(value: str) -> str:
    cleaned = normalize_text(value).strip(" .!?,;:\"'")
    if _INVALID_VALUE_RE.match(cleaned):
        return ""
    return cleaned


def _extract_from_clause(clause: str) -> dict[str, str]:
    updates: dict[str, str] = {}
    clause = normalize_text(clause)
    if not clause:
        return updates

    # Ignore negated or joking clauses unless they explicitly state a correction/still-true fact.
    if _JOKE_RE.search(clause):
        return updates
    if _NEGATION_RE.search(clause) and not re.search(
        r"\b(giờ|hiện tại|chuyển sang|vẫn là|mới)\b", clause, re.IGNORECASE
    ):
        return updates

    # Name (case-sensitive on the name tokens so lowercase words like 'và' are not matched)
    name_match = re.search(
        r"(?i:mình tên là|tên mình là|tên tôi là|tôi tên là|mình tên|tên là|tên)\s+([A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]*){0,4})",
        clause,
    )
    if name_match:
        candidate_name = _clean_value(name_match.group(1))
        if candidate_name and candidate_name.casefold() not in {"gì", "nào", "là gì"}:
            updates["name"] = candidate_name

    # Location (avoid temporary travel/meeting noise)
    if not _NOISE_LOCATION_RE.search(clause):
        # Prefer location after positive current-residence markers when available.
        loc_segment = clause
        pos_marker = re.search(
            r"(?:giờ|hiện tại|chuyển sang|đang sống ở|sống ở|đang ở|chuyển đến|chuyển về|ở)\s+(.+)$",
            clause,
            re.IGNORECASE,
        )
        if pos_marker:
            loc_segment = pos_marker.group(1)
        locs = find_known_locations(loc_segment)
        if locs and re.search(
            r"\b(sống ở|đang ở|ở|chuyển sang|chuyển đến|chuyển về|tại)\b", clause, re.IGNORECASE
        ):
            updates["location"] = locs[-1][0]
        elif not locs:
            loc_fallback = re.search(
                r"(?:đang sống ở|sống ở|chuyển sang sống ở|chuyển sang ở|hiện ở)\s+([^,.;!?]+)",
                clause,
                re.IGNORECASE,
            )
            if loc_fallback:
                candidate = _clean_value(loc_fallback.group(1))
                if candidate and not _NOISE_LOCATION_RE.search(candidate):
                    updates["location"] = candidate

    # Profession
    prof_match = re.search(
        r"(?:nghề(?: nghiệp)?(?: hiện tại)?(?: của mình)?\s+(?:vẫn là|là)|(?:mình|tôi)\s+(?:đang\s+)?làm(?:\s+nghề)?|chuyển sang làm)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if prof_match:
        prof = _clean_value(prof_match.group(1))
        if prof and not _JOKE_RE.search(prof) and not prof.casefold().startswith(("việc ", "theo ", "đúng ")):
            updates["profession"] = prof

    # Response style
    style_match = re.search(
        r"(?:thích trả lời|muốn trả lời|style trả lời(?: mong muốn)?(?: là)?|câu trả lời theo dạng|hãy trả lời|trả lời(?: thành)?)\s+([^.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if style_match and re.search(
        r"\b(ngắn gọn|chi tiết|gạch đầu dòng|bullet|đi thẳng|rõ ràng|style|phong cách|từng bước|tiếng anh|tiếng việt)\b",
        style_match.group(1),
        re.IGNORECASE,
    ):
        updates["response_style"] = _clean_value(style_match.group(1))

    # Interests
    interest_match = re.search(
        r"(?:quan tâm(?: nhiều)?(?: đến| tới)?|hứng thú với|đang tìm hiểu(?: về)?|thích lập trình|thích dùng|thích công nghệ)\s+([^.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if interest_match:
        updates["interests"] = _clean_value(interest_match.group(1))

    # Favorite drink
    drink_match = re.search(
        r"(?:thích uống|đồ uống yêu thích(?: là)?|mê uống)\s+([^.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if drink_match:
        updates["favorite_drink"] = _clean_value(drink_match.group(1))

    # Favorite food
    food_match = re.search(
        r"(?:thích ăn|món ăn yêu thích(?: là)?|mê ăn)\s+([^.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if food_match:
        updates["favorite_food"] = _clean_value(food_match.group(1))

    # Pet
    pet_match = re.search(
        r"(?:nuôi(?: một)?|thú cưng(?: của mình)?(?: là)?)\s+([^.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if pet_match:
        updates["pet"] = _clean_value(pet_match.group(1))

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        if _NOISE_LOCATION_RE.search(sentence) and not re.search(
            r"\b(giờ|hiện tại|chuyển sang|vẫn là)\b", sentence, re.IGNORECASE
        ):
            # Still allow non-location facts in other clauses if any, so split clauses below.
            pass

        clauses = re.split(r"[,;]\s*|\s+(?:chứ|nhưng|thay vì|dù trước đó)\s+", sentence, flags=re.IGNORECASE)
        for clause in clauses:
            clause_updates = _extract_from_clause(clause)
            updates.update(clause_updates)

    return {k: v for k, v in updates.items() if v}


def _shorten(text: str, limit: int = 120) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, preserving stable facts."""

    if not messages:
        return ""

    fact_lines: list[str] = []
    seen_facts: set[str] = set()
    recent_snippets: list[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            facts = extract_profile_updates(content)
            for key, value in facts.items():
                line = f"{key}: {value}"
                if line not in seen_facts:
                    seen_facts.add(line)
                    fact_lines.append(line)
        snippet = f"{role}: {_shorten(content)}"
        if not recent_snippets or recent_snippets[-1] != snippet:
            recent_snippets.append(snippet)

    if max_items > 0:
        recent_snippets = recent_snippets[-max_items:]
    else:
        recent_snippets = []

    parts: list[str] = []
    if fact_lines:
        parts.append("Facts: " + "; ".join(fact_lines))
    if recent_snippets:
        parts.append("History: " + " | ".join(recent_snippets))
    return "\n".join(parts)


def _merge_summaries(existing_summary: str, older_messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Merge existing summary with newly compacted messages without losing earlier facts."""

    fact_lines: list[str] = []
    seen_facts: set[str] = set()
    history_items: list[str] = []

    for line in (existing_summary or "").splitlines():
        if line.startswith("Facts: "):
            for item in line[len("Facts: ") :].split("; "):
                item = item.strip()
                if item and item not in seen_facts:
                    seen_facts.add(item)
                    fact_lines.append(item)
        elif line.startswith("History: "):
            for item in line[len("History: ") :].split(" | "):
                item = item.strip()
                if item:
                    history_items.append(item)

    new_summary = summarize_messages(older_messages, max_items=max_items)
    for line in new_summary.splitlines():
        if line.startswith("Facts: "):
            for item in line[len("Facts: ") :].split("; "):
                item = item.strip()
                if item and item not in seen_facts:
                    seen_facts.add(item)
                    fact_lines.append(item)
        elif line.startswith("History: "):
            for item in line[len("History: ") :].split(" | "):
                item = item.strip()
                if item and (not history_items or history_items[-1] != item):
                    history_items.append(item)

    if max_items > 0:
        history_items = history_items[-max_items:]
    else:
        history_items = []

    parts: list[str] = []
    if fact_lines:
        parts.append("Facts: " + "; ".join(fact_lines))
    if history_items:
        parts.append("History: " + " | ".join(history_items))
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, entry: dict[str, object]) -> int:
        total = estimate_tokens(str(entry.get("summary", "")))
        for msg in entry.get("messages", []):  # type: ignore[union-attr]
            total += estimate_tokens(msg.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if len(messages) > max(0, self.keep_messages) and self._thread_tokens(entry) > self.threshold_tokens:
            split_idx = len(messages) - max(0, self.keep_messages)
            older = messages[:split_idx]
            recent = messages[split_idx:]
            if older:
                entry["summary"] = _merge_summaries(str(entry.get("summary", "")), older)
                entry["messages"] = recent
                entry["compactions"] = int(entry.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[union-attr]
            "summary": str(entry.get("summary", "")),
            "compactions": int(entry.get("compactions", 0)),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id].get("compactions", 0))
