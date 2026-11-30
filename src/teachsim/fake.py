"""Offline stand-in models: run the whole pipeline with no API (tests, demos, dry runs)."""

from __future__ import annotations

import json
import re

from .llm import ScriptedLLM

_MOVES = ["explain", "ask_question", "give_feedback", "correct_misconception", "check_understanding", "summarize"]


def fake_teacher(objective_ids: list[str], misconception_ids: list[str], student_names: list[str]) -> ScriptedLLM:
    """Cycles through moves and objectives and ends on its 6th turn. It calls on the first raised
    hand it sees, opens the floor ("anyone") every third turn, and otherwise addresses students
    in turn."""
    state = {"n": 0}

    def reply(messages: list[dict]) -> str:
        n = state["n"]
        state["n"] += 1
        move = _MOVES[n % len(_MOVES)]
        hands = re.search(r"^Hands raised: (.+)$", messages[-1]["content"], flags=re.MULTILINE)
        if hands:
            speaker = hands.group(1).split(", ")[0]
        elif n % 3 == 2:
            speaker = "anyone"
        else:
            speaker = student_names[n % len(student_names)]
        return json.dumps(
            {
                "say": f"[fake teacher turn {n}: {move}]",
                "move": move,
                "targets": [objective_ids[n % len(objective_ids)]],
                "misconception_target": misconception_ids[n % len(misconception_ids)]
                if move == "correct_misconception" and misconception_ids
                else None,
                "next_speaker": speaker,
                "end_lesson": n >= 5,
            }
        )

    return ScriptedLLM(reply, model="fake-teacher")


def fake_student() -> ScriptedLLM:
    """Gives a fixed placeholder reply. It must not echo its instructions: they contain the hidden
    plan, which would then leak into the transcript the teacher sees."""

    def reply(messages: list[dict]) -> str:
        user = messages[-1]["content"]
        if "Quiz:" in user:
            ids = re.findall(r"^(\S+)\. ", user, flags=re.MULTILINE)
            return json.dumps({"answers": {i: 0 for i in ids}})
        return json.dumps({"say": "[fake student reply]"})

    return ScriptedLLM(reply, model="fake-student")
