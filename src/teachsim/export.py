"""Turn episode logs into training examples (chat-format JSONL)."""

from __future__ import annotations

import json
from typing import Iterable, Iterator

FORMATS = ("episodes", "teacher_sft", "student_sft")


def read_episodes(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _transcript(turns: list[dict]) -> str:
    return "\n".join(f"{t['name']}: {t['text']}" for t in turns) or "(the lesson has not started yet)"


def _hands(turn: dict) -> str:
    """Raised hands are something a real teacher sees, so they belong in the input."""
    names = turn["labels"].get("hands_raised") or []
    return f"\nHands raised: {', '.join(names)}" if names else ""


def teacher_examples(ep: dict) -> Iterator[dict]:
    """One example per teacher turn: context = lesson + transcript so far, target = the turn.
    Hidden student state is NOT in the input, only in metadata, so a model trained on it learns
    to teach from what a real teacher can observe."""
    roster = ", ".join(s["name"] for s in ep["students"])
    system = (
        f"You are a teacher running a small-group lesson on {ep['lesson']['topic']}. "
        f"Students: {roster}. Give your next turn."
    )
    for i, t in enumerate(ep["turns"]):
        if t["role"] != "teacher":
            continue
        yield {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": _transcript(ep["turns"][:i]) + _hands(t)},
                {"role": "assistant", "content": t["text"]},
            ],
            "meta": {
                "episode_id": ep["episode_id"],
                "turn": t["idx"],
                "strategy": ep["teacher"]["strategy"],
                "labels": t["labels"],
                "state_before": ep["turns"][i - 1]["state_after"] if i else ep["initial_state"],
                "episode_summary": ep["summary"],
            },
        }


def student_examples(ep: dict) -> Iterator[dict]:
    """One example per student turn, conditioned on the archetype and the hidden plan, i.e. data
    for training a better student simulator."""
    by_id = {s["id"]: s for s in ep["students"]}
    for i, t in enumerate(ep["turns"]):
        if t["role"] != "student":
            continue
        s = by_id[t["speaker"]]
        state = ep["turns"][i - 1]["state_after"][s["id"]]
        system = (
            f"Simulate {s['name']}, a '{s['archetype']}' student ({s['style']}) in a lesson on "
            f"{ep['lesson']['topic']}. Hidden state: {json.dumps(state)}. Plan for this turn: "
            f"{json.dumps(t['labels'])}."
        )
        yield {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": _transcript(ep["turns"][:i])},
                {"role": "assistant", "content": t["text"]},
            ],
            "meta": {"episode_id": ep["episode_id"], "turn": t["idx"], "student": s["id"], "archetype": s["archetype"]},
        }


def export(episodes: Iterable[dict], fmt: str) -> Iterator[dict]:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    if fmt == "episodes":
        yield from episodes
        return
    fn = teacher_examples if fmt == "teacher_sft" else student_examples
    for ep in episodes:
        yield from fn(ep)
