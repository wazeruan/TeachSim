"""Hidden learner state and the rules that move it.

The simulator, not the student model, decides what a student knows and whether each answer
is right. The student model only puts that decision into words. This keeps LLM students
from "getting it" faster than their profile allows, and gives every turn a ground-truth label.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .lesson import Lesson
from .profiles import ARCHETYPES, StudentProfile

QUESTION_MOVES = {"ask_question", "check_understanding"}
# How much each teacher move teaches the objectives it targets (questions mostly elicit).
MOVE_WEIGHT = {
    "explain": 1.0,
    "worked_example": 1.0,
    "correct_misconception": 1.0,
    "give_feedback": 0.8,
    "summarize": 0.6,
    "ask_question": 0.4,
    "check_understanding": 0.4,
}

# How much a held misconception slows learning of the objective it blocks.
MISCONCEPTION_DRAG = 0.3
# Bonus multiplier when the teacher speaks to this student directly.
ADDRESSED_BONUS = 1.5
# Gain from producing a correct answer yourself (retrieval practice).
PRACTICE_GAIN = 0.05


@dataclass
class LearnerState:
    mastery: dict[str, float]
    misconceptions: set[str]
    attended_last: bool = True

    @classmethod
    def from_profile(cls, p: StudentProfile) -> "LearnerState":
        return cls(dict(p.prior_mastery), set(p.misconceptions))

    def snapshot(self) -> dict:
        return {
            "mastery": {k: round(v, 3) for k, v in self.mastery.items()},
            "misconceptions": sorted(self.misconceptions),
        }


@dataclass
class TeacherMove:
    move: str
    targets: list[str]
    misconception_target: str | None
    addressed: str | None  # student id, or None for the whole class


@dataclass
class StudentPlan:
    """What the student will do this turn, decided before the student model writes it."""

    intent: str  # answer | question | confusion | acknowledge | challenge | off_topic
    objective: str | None = None
    correct: bool | None = None  # only for answers
    misconception: str | None = None  # a held belief the turn must express
    attended: bool = True
    question_type: str | None = None  # clarification | leading | extension (intent == "question")
    raised_hand: bool = False  # the student had raised a hand and was called on

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def blocking(state: LearnerState, lesson: Lesson, objective: str) -> list[str]:
    return sorted(m for m in state.misconceptions if lesson.misconception(m).objective == objective)


def apply_teacher_move(
    state: LearnerState, profile: StudentProfile, move: TeacherMove, lesson: Lesson, rng: random.Random
) -> list[dict]:
    """Update one student's state after a teacher turn; return the events that happened."""
    addressed = move.addressed == profile.id
    attended = addressed or rng.random() < profile.engagement
    state.attended_last = attended
    if not attended:
        return [{"type": "missed_turn"}]
    events: list[dict] = []
    for oid in move.targets:
        if oid not in state.mastery:
            continue
        before = state.mastery[oid]
        gain = (
            profile.learning_rate
            * (1.0 - before)
            * MOVE_WEIGHT.get(move.move, 1.0)
            * (ADDRESSED_BONUS if addressed else 1.0)
        )
        if blocking(state, lesson, oid):
            gain *= MISCONCEPTION_DRAG
        state.mastery[oid] = min(1.0, before + gain)
        if gain > 0:
            events.append({"type": "learned", "objective": oid, "delta": round(state.mastery[oid] - before, 3)})
    mid = move.misconception_target
    if mid and mid in state.misconceptions:
        p_resolve = (1.0 - profile.resistance) * (1.0 if addressed else 0.5)
        if rng.random() < p_resolve:
            state.misconceptions.discard(mid)
            events.append({"type": "misconception_resolved", "misconception": mid})
        else:
            events.append({"type": "misconception_persisted", "misconception": mid})
    return events


def plan_student_turn(
    state: LearnerState, profile: StudentProfile, move: TeacherMove, lesson: Lesson, rng: random.Random
) -> StudentPlan:
    """Decide intent and correctness from the hidden state."""
    if not state.attended_last:
        intent = "off_topic" if profile.archetype == "distracted" and rng.random() < 0.5 else "confusion"
        return StudentPlan(intent=intent, attended=False)

    targets = [t for t in move.targets if t in state.mastery]
    target = _focus(targets, move, state, lesson)
    if move.move in QUESTION_MOVES and target:
        return plan_answer(state, target, lesson, rng)

    # Not a question: react to the explanation. A held belief about the objective colours
    # whatever the student says, so the plan carries it and the label stays truthful.
    mis = None
    if target:
        held = blocking(state, lesson, target)
        mis = held[0] if held else None
        if mis and profile.resistance >= 0.6 and rng.random() < 0.6:
            return StudentPlan("challenge", target, misconception=mis)
        m = state.mastery[target]
        if m < 0.35 and rng.random() < 0.7:
            return StudentPlan("confusion", target, misconception=mis)
        if profile.archetype == "curious_advanced" and rng.random() < 0.6:
            return plan_question(state, profile, target, lesson, rng)
    return StudentPlan("acknowledge", target, misconception=mis)


def plan_answer(state: LearnerState, objective: str, lesson: Lesson, rng: random.Random) -> StudentPlan:
    """Answer a question on ``objective``. A held belief about it is expressed with p=0.8; any
    other wrong answer from a student holding that belief is still attributed to it, because the
    student model voices beliefs it was told it holds."""
    held = blocking(state, lesson, objective)
    if held and rng.random() < 0.8:
        return StudentPlan("answer", objective, correct=False, misconception=held[0])
    correct = rng.random() < 0.1 + 0.85 * state.mastery[objective]
    return StudentPlan("answer", objective, correct=correct, misconception=None if correct or not held else held[0])


def maybe_raise_hand(
    state: LearnerState, profile: StudentProfile, move: TeacherMove, lesson: Lesson, rng: random.Random
) -> str | None:
    """After a teacher turn, an attending student who was not addressed may raise a hand.
    Returns the objective the question will be about, or None.

    Most types ask more the less they understand: p = base * (0.5 + (1 - m)).
    Curiosity-driven types ask more the more they understand: p = base * (0.5 + m).
    """
    if move.addressed == profile.id or not state.attended_last:
        return None
    targets = [t for t in move.targets if t in state.mastery]
    if not targets:
        return None
    a = ARCHETYPES[profile.archetype]
    target = _focus(targets, move, state, lesson)
    m = state.mastery[target]
    p = a.hand_raise * (0.5 + (m if a.curiosity_driven else 1.0 - m))
    return target if rng.random() < min(0.9, p) else None


def plan_question(
    state: LearnerState, profile: StudentProfile, objective: str, lesson: Lesson, rng: random.Random,
    *, raised_hand: bool = False,
) -> StudentPlan:
    """A student-initiated question, typed by what the student knows and believes:
    leading (assumes a held wrong belief), clarification (shaky understanding), or extension."""
    held = blocking(state, lesson, objective)
    mis = held[0] if held else None
    if mis and (profile.resistance >= 0.6 or rng.random() < 0.5):
        qtype = "leading"
    elif state.mastery[objective] < 0.5:
        qtype = "clarification"
    else:
        qtype = "extension"
    return StudentPlan("question", objective, misconception=mis, question_type=qtype, raised_hand=raised_hand)


def _focus(targets: list[str], move: TeacherMove, state: LearnerState, lesson: Lesson) -> str | None:
    """The objective a turn hinges on: the one behind the misconception the teacher is probing,
    else the student's weakest targeted objective (a multi-part answer is only as right as its
    weakest part)."""
    if not targets:
        return None
    if move.misconception_target:
        oid = lesson.misconception(move.misconception_target).objective
        if oid in targets:
            return oid
    return min(targets, key=lambda t: state.mastery[t])


def apply_student_turn(state: LearnerState, plan: StudentPlan) -> list[dict]:
    if plan.intent == "answer" and plan.correct and plan.objective:
        before = state.mastery[plan.objective]
        state.mastery[plan.objective] = min(1.0, before + PRACTICE_GAIN * (1.0 - before))
        return [{"type": "practice", "objective": plan.objective, "delta": round(state.mastery[plan.objective] - before, 3)}]
    return []


def describe_state(state: LearnerState, lesson: Lesson) -> str:
    """The student's knowledge in words, for the student model's prompt."""
    lines = []
    for o in lesson.objectives:
        m = state.mastery[o.id]
        if m < 0.35:
            level = "You do NOT understand this yet"
        elif m < 0.7:
            level = "You partly understand this but are shaky and make mistakes"
        else:
            level = "You understand this well"
        lines.append(f"- {o.description}: {level}.")
    for mid in sorted(state.misconceptions):
        lines.append(f"- You sincerely believe: \"{lesson.misconception(mid).belief}\"")
    return "\n".join(lines)


@dataclass
class ClassState:
    students: dict[str, LearnerState] = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {sid: s.snapshot() for sid, s in self.students.items()}
