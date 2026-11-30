"""Student archetypes and how a concrete simulated student is drawn from one."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from .lesson import Lesson


@dataclass(frozen=True)
class Archetype:
    name: str
    style: str  # how this student talks; shown to the student model
    prior: float  # mean starting mastery per objective, 0..1
    engagement: float  # probability of attending a teacher turn not addressed to them
    learning_rate: float  # fraction of the remaining gap closed by one attended teaching move
    resistance: float  # probability a held misconception survives a direct correction
    n_misconceptions: int
    talkativeness: float  # weight when the teacher addresses "anyone"
    hand_raise: float  # base chance of raising a hand after a teacher turn not addressed to them
    curiosity_driven: bool = False  # asks more when it understands more (else: when confused)


ARCHETYPES: dict[str, Archetype] = {
    a.name: a
    for a in [
        Archetype(
            "struggling",
            "Hesitant and unsure. Short sentences, often says what confuses them, asks for things to be "
            "repeated, sometimes makes arithmetic slips.",
            prior=0.15, engagement=0.8, learning_rate=0.2, resistance=0.5, n_misconceptions=2, talkativeness=0.8, hand_raise=0.3,
        ),
        Archetype(
            "overconfident",
            "Confident and quick to answer, even when wrong. Defends their own ideas and pushes back "
            "before accepting a correction.",
            prior=0.4, engagement=0.7, learning_rate=0.25, resistance=0.8, n_misconceptions=2, talkativeness=1.3, hand_raise=0.25,
        ),
        Archetype(
            "passive",
            "Quiet. Gives minimal answers ('ok', 'I think so', 'maybe 5?') and rarely asks questions.",
            prior=0.3, engagement=0.55, learning_rate=0.2, resistance=0.5, n_misconceptions=1, talkativeness=0.5, hand_raise=0.03,
        ),
        Archetype(
            "curious_advanced",
            "Engaged and quick. Asks 'why' and 'what if' questions, connects ideas to other topics.",
            prior=0.65, engagement=0.95, learning_rate=0.4, resistance=0.2, n_misconceptions=0, talkativeness=1.2, hand_raise=0.35, curiosity_driven=True,
        ),
        Archetype(
            "distracted",
            "Easily distracted. Sometimes drifts off-topic or admits they missed what was said.",
            prior=0.3, engagement=0.4, learning_rate=0.25, resistance=0.4, n_misconceptions=1, talkativeness=0.9, hand_raise=0.1,
        ),
    ]
}

DEFAULT_NAMES = ["Ana", "Ben", "Chloe", "Dev", "Ema", "Felix", "Gia", "Hugo", "Iris", "Jon"]


@dataclass
class StudentProfile:
    id: str
    name: str
    archetype: str
    style: str
    engagement: float
    learning_rate: float
    resistance: float
    talkativeness: float
    prior_mastery: dict[str, float]
    misconceptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def make_student(
    archetype: str,
    lesson: Lesson,
    rng: random.Random,
    *,
    sid: str,
    name: str,
    misconceptions: list[str] | None = None,
) -> StudentProfile:
    """Draw a student: noisy prior mastery, and misconceptions sampled from the lesson catalog.

    An objective blocked by a held misconception starts at most at 0.3 mastery.
    """
    if archetype not in ARCHETYPES:
        raise ValueError(f"unknown archetype {archetype!r}; choose from {sorted(ARCHETYPES)}")
    a = ARCHETYPES[archetype]
    if misconceptions is None:
        pool = [m.id for m in lesson.misconceptions]
        misconceptions = sorted(rng.sample(pool, min(a.n_misconceptions, len(pool))))
    blocked = {lesson.misconception(m).objective for m in misconceptions}
    prior = {}
    for o in lesson.objectives:
        p = min(1.0, max(0.0, rng.gauss(a.prior, 0.1)))
        prior[o.id] = round(min(p, 0.3) if o.id in blocked else p, 3)
    return StudentProfile(
        id=sid,
        name=name,
        archetype=a.name,
        style=a.style,
        engagement=a.engagement,
        learning_rate=a.learning_rate,
        resistance=a.resistance,
        talkativeness=a.talkativeness,
        prior_mastery=prior,
        misconceptions=list(misconceptions),
    )


def make_class(archetypes: list[str], lesson: Lesson, rng: random.Random) -> list[StudentProfile]:
    names = list(DEFAULT_NAMES)
    rng.shuffle(names)
    return [
        make_student(a, lesson, rng, sid=f"s{i + 1}", name=names[i % len(names)])
        for i, a in enumerate(archetypes)
    ]
