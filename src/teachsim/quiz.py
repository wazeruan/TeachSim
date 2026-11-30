"""Quizzes: answers sampled from hidden state (free), and an optional in-character LLM quiz."""

from __future__ import annotations

import random

from .lesson import Lesson
from .llm import LLM, chat_json
from .profiles import StudentProfile
from .state import LearnerState, describe_state

MISCONCEPTION_PICK = 0.85


def sample_quiz(state: LearnerState, lesson: Lesson, rng: random.Random) -> dict:
    """Answer every quiz item from the hidden state.

    A held misconception with a matching distractor picks it with probability 0.85; otherwise
    the chance of a correct answer rises from guessing (1/choices) to 1 with mastery.
    """
    answers = {}
    for q in lesson.quiz:
        held = [m for m in sorted(state.misconceptions) if m in q.distractors]
        if held and rng.random() < MISCONCEPTION_PICK:
            pick, why = q.distractors[held[0]], held[0]
        else:
            guess = 1.0 / len(q.choices)
            p = guess + (1.0 - guess) * state.mastery[q.objective]
            if rng.random() < p:
                pick, why = q.answer, None
            else:
                wrong = [i for i in range(len(q.choices)) if i != q.answer]
                pick, why = rng.choice(wrong), None
        answers[q.id] = {"choice": pick, "correct": pick == q.answer, "misconception": why}
    return _score(answers)


def llm_quiz(
    llm: LLM, profile: StudentProfile, state: LearnerState, lesson: Lesson, *, temperature: float, max_tokens: int
) -> tuple[dict, dict]:
    """Ask the student model to take the quiz in character. Measures how faithfully the model
    plays the hidden state (compare with sample_quiz); one call per student."""
    items = "\n".join(
        f"{q.id}. {q.question}\n" + "\n".join(f"   {i}) {c}" for i, c in enumerate(q.choices)) for q in lesson.quiz
    )
    system = (
        "You are role-playing a student taking a short quiz for an education research simulation. "
        "Answer exactly as this student would, given what they know and believe. Do not use any "
        "knowledge beyond it; if the student would guess, guess.\n\n"
        f"What the student knows and believes:\n{describe_state(state, lesson)}"
    )
    user = (
        f"Quiz:\n{items}\n\nReply with ONLY a JSON object mapping each question id to the chosen "
        'option number, e.g. {"answers": {"q1": 0, "q2": 2}}.'
    )
    call = chat_json(
        llm,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        ("answers",),
        temperature=temperature,
        max_tokens=max_tokens,
    )
    raw = (call.obj or {}).get("answers") or {}
    answers = {}
    for q in lesson.quiz:
        try:
            pick = int(raw.get(q.id))
        except (TypeError, ValueError):
            pick = None
        answers[q.id] = {"choice": pick, "correct": pick == q.answer, "misconception": None}
    meta = {"model": call.model, "calls": call.attempts, "parsed": call.obj is not None, "usage": call.usage}
    return _score(answers), meta


def _score(answers: dict) -> dict:
    n = len(answers)
    correct = sum(a["correct"] for a in answers.values())
    return {"answers": answers, "correct": correct, "total": n, "score": round(correct / n, 3) if n else None}
