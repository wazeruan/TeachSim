"""Lesson specs: objectives, a catalog of misconceptions, and a multiple-choice quiz."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


class LessonError(ValueError):
    pass


@dataclass
class Objective:
    id: str
    description: str


@dataclass
class Misconception:
    id: str
    objective: str  # the objective this wrong belief blocks
    belief: str  # stated in the student's voice, e.g. "c is always the longest leg"
    correction: str  # what a teacher must establish to dislodge it


@dataclass
class QuizItem:
    id: str
    objective: str
    question: str
    choices: list[str]
    answer: int  # index into choices
    # misconception id -> the choice a student holding it would pick
    distractors: dict[str, int] = field(default_factory=dict)


@dataclass
class Lesson:
    id: str
    topic: str
    audience: str
    objectives: list[Objective]
    misconceptions: list[Misconception]
    quiz: list[QuizItem]
    notes: str = ""

    def objective(self, oid: str) -> Objective:
        for o in self.objectives:
            if o.id == oid:
                return o
        raise KeyError(oid)

    def misconception(self, mid: str) -> Misconception:
        for m in self.misconceptions:
            if m.id == mid:
                return m
        raise KeyError(mid)

    def to_dict(self) -> dict:
        return asdict(self)


def lesson_from_dict(d: dict) -> Lesson:
    try:
        lesson = Lesson(
            id=str(d["id"]),
            topic=str(d["topic"]),
            audience=str(d.get("audience", "")),
            objectives=[Objective(**o) for o in d["objectives"]],
            misconceptions=[Misconception(**m) for m in d.get("misconceptions", [])],
            quiz=[QuizItem(**q) for q in d.get("quiz", [])],
            notes=str(d.get("notes", "")),
        )
    except (KeyError, TypeError) as e:
        raise LessonError(f"malformed lesson: {e}") from e
    validate_lesson(lesson)
    return lesson


def load_lesson(path: str | Path) -> Lesson:
    with open(path, encoding="utf-8") as f:
        return lesson_from_dict(yaml.safe_load(f))


def validate_lesson(lesson: Lesson) -> None:
    obj_ids = [o.id for o in lesson.objectives]
    mis_ids = [m.id for m in lesson.misconceptions]
    if not obj_ids:
        raise LessonError("lesson needs at least one objective")
    for ids, kind in ((obj_ids, "objective"), (mis_ids, "misconception"), ([q.id for q in lesson.quiz], "quiz item")):
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise LessonError(f"duplicate {kind} ids: {sorted(dupes)}")
    for m in lesson.misconceptions:
        if m.objective not in obj_ids:
            raise LessonError(f"misconception {m.id} refers to unknown objective {m.objective}")
    for q in lesson.quiz:
        if q.objective not in obj_ids:
            raise LessonError(f"quiz item {q.id} refers to unknown objective {q.objective}")
        if len(q.choices) < 2 or not 0 <= q.answer < len(q.choices):
            raise LessonError(f"quiz item {q.id} needs >=2 choices and a valid answer index")
        for mid, idx in q.distractors.items():
            if mid not in mis_ids:
                raise LessonError(f"quiz item {q.id} distractor refers to unknown misconception {mid}")
            if not 0 <= idx < len(q.choices) or idx == q.answer:
                raise LessonError(f"quiz item {q.id} distractor for {mid} must be a wrong choice")
