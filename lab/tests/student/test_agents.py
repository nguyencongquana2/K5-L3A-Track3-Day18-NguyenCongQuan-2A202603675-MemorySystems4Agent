from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config for student tests."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "- Nơi ở: Đà Nẵng\n- Nơi cũ: Đà Nẵng\n")
    store.write_text("bob", "- Nơi ở: Hà Nội\n")
    assert path.exists()
    assert store.edit_text("alice", "Đà Nẵng", "Huế") is True
    assert store.read_text("alice") == "- Nơi ở: Huế\n- Nơi cũ: Đà Nẵng\n"
    assert store.edit_text("alice", "Sài Gòn", "Huế") is False
    assert store.read_text("bob") == "- Nơi ở: Hà Nội\n"
    assert store.file_size("alice") == len(store.read_text("alice").encode("utf-8"))

    with pytest.raises(ValueError):
        store.path_for("../../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve earlier facts."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("long-thread", "user", "Mình tên là Minh Khang.")
    for i in range(15):
        manager.append(
            "long-thread",
            "user",
            f"Đoạn ghi chú kỹ thuật dài để kích hoạt cơ chế nén ngữ cảnh lần {i}. " * 6,
        )

    ctx = manager.context("long-thread")
    assert manager.compaction_count("long-thread") >= 1
    assert len(ctx["messages"]) == 2
    assert "minh khang" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("other-thread") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across instances/sessions while baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("u1", "t1", "Mình tên là Bảo Ngọc. Mình ở Cần Thơ.")
    assert "bảo ngọc" in _norm(baseline.reply("u1", "t1", "Mình tên gì?")["response"])
    assert "bảo ngọc" not in _norm(baseline.reply("u1", "t2", "Mình tên gì?")["response"])
    assert baseline.memory_file_size("u1") == 0

    advanced = AdvancedAgent(cfg, force_offline=True)
    advanced.reply("u1", "t1", "Mình tên là Bảo Ngọc. Mình đang sống ở Cần Thơ.")
    advanced.reply("u1", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.")
    advanced.reply("u1", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    assert advanced.memory_file_size("u1") > 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("u1", "t-fresh", "Mình tên gì và hiện đang ở đâu?")["response"])
    assert "bảo ngọc" in ans
    assert "quy nhơn" in ans
    assert "cần thơ" not in ans
    assert "tokyo" not in ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(25):
        msg = f"Bối cảnh hệ thống memory và đánh giá hiệu năng agent lượt {idx}. " * 8
        baseline.reply("reader", "long", msg)
        advanced.reply("reader", "long", msg)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
