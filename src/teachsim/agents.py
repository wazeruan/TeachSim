"""Prompts and single-turn calls for the teacher and student models."""

from __future__ import annotations

from dataclasses import dataclass

from .lesson import Lesson
from .llm import LLM, JSONCall, chat_json
from .profiles import StudentProfile
from .state import LearnerState, StudentPlan, describe_state

STRATEGIES = {
    "socratic": "Teach mainly through guiding questions. Let students reason their way to ideas; rarely "
    "state an answer outright. When a student is wrong, ask a question that exposes the problem.",
    "direct": "Explain each idea clearly and concisely, give a short example, then check understanding "
    "with a question to a specific student. Correct errors explicitly.",
    "worked_example": "Lead with fully worked examples, step by step, then have a student try a similar "
    "problem. Point out the key step where people usually go wrong.",
}

MOVES = [
    "explain",
    "ask_question",
    "check_understanding",
    "give_feedback",
    "correct_misconception",
    "worked_example",
    "summarize",
]

TEACHER_KEYS = ("say", "move", "targets", "misconception_target", "next_speaker", "end_lesson")


@dataclass
class TeacherConfig:
    strategy: str = "direct"
    name: str = "Teacher"
    knows_misconception_catalog: bool = True
    temperature: float = 0.7
    max_tokens: int = 1500


def render_transcript(turns: list[dict], window: int = 20) -> str:
    shown = turns[-window:]
    lines = [f"{t['name']}: {t['text']}" for t in shown]
    if len(turns) > window:
        lines.insert(0, f"[{len(turns) - window} earlier turns omitted]")
    return "\n".join(lines) if lines else "(the lesson has not started yet)"


def teacher_messages(
    lesson: Lesson,
    cfg: TeacherConfig,
    students: list[StudentProfile],
    turns: list[dict],
    turns_left: int,
    hands: list[str] | None = None,
) -> list[dict]:
    if cfg.strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {cfg.strategy!r}; choose from {sorted(STRATEGIES)}")
    objectives = "\n".join(f"- {o.id}: {o.description}" for o in lesson.objectives)
    roster = ", ".join(s.name for s in students)
    catalog = ""
    if cfg.knows_misconception_catalog and lesson.misconceptions:
        catalog = "\nCommon misconceptions for this topic (you do not know which student holds which):\n" + "\n".join(
            f"- {m.id}: \"{m.belief}\" (fix: {m.correction})" for m in lesson.misconceptions
        )
    notes = f"\nLesson notes:\n{lesson.notes}\n" if lesson.notes else ""
    system = f"""You are {cfg.name}, a teacher running a live small-group lesson.
Topic: {lesson.topic}
Audience: {lesson.audience or 'students'}
Students present: {roster}

Learning objectives:
{objectives}
{catalog}{notes}
Teaching approach: {STRATEGIES[cfg.strategy]}

Each reply is ONE turn of the lesson. Speak naturally, 1-4 sentences, no stage directions.
Usually end by addressing one student by name so they respond, and involve every student over
the lesson, not just one. Students may raise a hand to ask something; you will see "Hands raised".
Call on a student by name to hear their question, when it suits the lesson.

Reply with ONLY a JSON object:
{{"say": "<your spoken words>",
  "move": one of {MOVES},
  "targets": [objective ids this turn works on],
  "misconception_target": "<misconception id you are deliberately addressing>" or null,
  "next_speaker": "<a student's name>" or "anyone" or "none",
  "end_lesson": true only when the objectives are covered or time is up}}"""
    user = (
        f"Transcript so far:\n{render_transcript(turns)}\n\n"
        f"{hands_line(hands)}"
        f"Turns left in the lesson: {turns_left}. Give your next turn as JSON."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def hands_line(hands: list[str] | None) -> str:
    return f"Hands raised: {', '.join(hands)}\n" if hands else ""


def teacher_turn(
    llm: LLM,
    lesson: Lesson,
    cfg: TeacherConfig,
    students: list[StudentProfile],
    turns: list[dict],
    turns_left: int,
    hands: list[str] | None = None,
) -> JSONCall:
    return chat_json(
        llm,
        teacher_messages(lesson, cfg, students, turns, turns_left, hands),
        ("say",),
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )


def normalize_teacher(obj: dict, lesson: Lesson, students: list[StudentProfile]) -> dict:
    """Clean a teacher JSON reply into known values; unknown ids are dropped, not trusted."""
    obj_ids = {o.id for o in lesson.objectives}
    mis_ids = {m.id for m in lesson.misconceptions}
    targets = obj.get("targets") or []
    if isinstance(targets, str):
        targets = [targets]
    move = obj.get("move") if obj.get("move") in MOVES else "explain"
    mt = obj.get("misconception_target")
    nxt = str(obj.get("next_speaker") or "anyone").strip()
    by_name = {s.name.lower(): s.id for s in students}
    addressed = by_name.get(nxt.lower())
    if addressed is None and nxt.lower() not in ("none", "anyone", "all", "everyone"):
        # tolerate "Ana?" or "Ana, then Ben"
        addressed = next((sid for nm, sid in by_name.items() if nm in nxt.lower()), None)
    return {
        "say": str(obj.get("say", "")).strip(),
        "move": move,
        "targets": [t for t in targets if t in obj_ids],
        "misconception_target": mt if mt in mis_ids else None,
        "next_speaker_raw": nxt,
        "addressed": addressed,
        "wants_floor": nxt.lower() == "none",
        "end_lesson": bool(obj.get("end_lesson", False)),
    }


def plan_instruction(plan: StudentPlan, lesson: Lesson) -> str:
    topic = lesson.objective(plan.objective).description if plan.objective else "what the teacher just said"
    belief = lesson.misconception(plan.misconception).belief if plan.misconception else None
    lead = "You raised your hand and the teacher called on you. " if plan.raised_hand else ""
    if plan.intent == "answer":
        if plan.correct:
            return f"{lead}Answer the teacher's question (about: {topic}) CORRECTLY, in your own words."
        if belief:
            return (f"{lead}Answer the teacher's question, but reason from your belief \"{belief}\", so your "
                    "answer is wrong in exactly that way. You do not realize it is wrong.")
        return (f"{lead}Answer the teacher's question, but make a plausible mistake (a gap in understanding or "
                "a slip). You do not realize it is wrong.")
    still = f" You still believe \"{belief}\", and what you say reflects it." if belief else ""
    if plan.intent == "confusion":
        if not plan.attended:
            return "You were not paying attention to the teacher's last turn. Admit it or ask them to repeat."
        return f"Say honestly what confuses you about: {topic}.{still}"
    if plan.intent == "challenge":
        return f"Push back on the teacher, arguing from your belief \"{belief}\"."
    if plan.intent == "question":
        if plan.question_type == "leading" and belief:
            return (f"{lead}Ask a question that assumes your belief \"{belief}\" is right, "
                    "e.g. \"so you just ..., right?\".")
        if plan.question_type == "clarification":
            return f"{lead}Ask about the part of this you do not get: {topic}.{still}"
        return (f"{lead}Ask a curious 'why' or 'what if' question that goes beyond what was just covered "
                f"(the topic: {topic}).{still}")
    if plan.intent == "off_topic":
        return "Say something brief and off-topic; your mind has wandered."
    return ("React briefly: agree, or put what you understood in your own words. Stay consistent with what "
            f"you know.{still}")


def student_messages(
    profile: StudentProfile, state: LearnerState, plan: StudentPlan, lesson: Lesson, turns: list[dict], teacher_name: str
) -> list[dict]:
    system = f"""You are role-playing {profile.name}, a student in a lesson on "{lesson.topic}", for an education research simulation.
Personality and way of speaking: {profile.style}

What {profile.name} currently knows and believes (this is exact; never use knowledge beyond it):
{describe_state(state, lesson)}

Speak as {profile.name} only: 1-3 short sentences, natural spoken language, no stage directions.
Reply with ONLY a JSON object: {{"say": "<what {profile.name} says>"}}"""
    user = (
        f"Transcript so far:\n{render_transcript(turns)}\n\n"
        f"{teacher_name} is waiting for {profile.name} to speak.\n"
        f"For this turn: {plan_instruction(plan, lesson)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def student_turn(
    llm: LLM,
    profile: StudentProfile,
    state: LearnerState,
    plan: StudentPlan,
    lesson: Lesson,
    turns: list[dict],
    teacher_name: str,
    *,
    temperature: float,
    max_tokens: int,
) -> JSONCall:
    return chat_json(
        llm,
        student_messages(profile, state, plan, lesson, turns, teacher_name),
        ("say",),
        temperature=temperature,
        max_tokens=max_tokens,
    )
