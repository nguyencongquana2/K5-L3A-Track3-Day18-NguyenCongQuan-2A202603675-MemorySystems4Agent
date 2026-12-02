from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if item and _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline mode."""

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    score = recall_points(cleaned, expected) * 4.0
    lowered = _norm(cleaned)
    if "chưa có thông tin" not in lowered and "không biết" not in lowered:
        score += 0.5
    if 10 <= len(cleaned) <= 300:
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using fresh recall threads."""

    unique_users: list[str] = []
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in unique_users:
            unique_users.append(uid)

    before_bytes = sum(agent.memory_file_size(uid) for uid in unique_users)

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{agent_name}::{conv_id}::train"
        all_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}::{conv_id}::recall-{q_idx}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = sum(agent.memory_file_size(uid) for uid in unique_users)
    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in all_threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in all_threads),
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=after_bytes - before_bytes,
        compactions=sum(agent.compaction_count(t) for t in all_threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table with all six required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
            f"| {row.recall_score:.2f} | {row.response_quality:.2f} "
            f"| {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory() as tmpdir:
        suite_config = replace(base_config, state_dir=Path(tmpdir) / "state")
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    return f"## {title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_path = root / "lab" / "raw-data" / "conversations.json"
    stress_path = root / "lab" / "raw-data" / "advanced_long_context.json"

    print(_run_suite("Standard Benchmark", standard_path, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark", stress_path, config))


if __name__ == "__main__":
    main()
