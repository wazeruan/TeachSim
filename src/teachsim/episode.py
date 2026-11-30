"""One simulated lesson: teacher and students take turns, the hidden state moves, everything is logged."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone

from . import __version__
from .agents import TeacherConfig, normalize_teacher, student_turn, teacher_turn
from .lesson import Lesson
from .llm import LLM, LLMError
from .profiles import StudentProfile
from .quiz import llm_quiz, sample_quiz
from .state import (
    QUESTION_MOVES,
    LearnerState,
    TeacherMove,
    apply_student_turn,
    apply_teacher_move,
    maybe_raise_hand,
    plan_question,
    plan_student_turn,
)

SCHEMA_VERSION = 2
MAX_TEACHER_STREAK = 2  # the teacher may hold the floor this many turns in a row
HAND_TTL = 2  # a raised hand stays visible to the teacher for this many teacher turns


@dataclass
class StudentModelConfig:
    temperature: float = 0.9
    max_tokens: int = 800


def run_episode(
    lesson: Lesson,
    students: list[StudentProfile],
    teacher_llm: LLM,
    student_llm: LLM,
    *,
    teacher_cfg: TeacherConfig,
    student_cfg: StudentModelConfig = StudentModelConfig(),
    seed: int = 0,
    max_turns: int = 16,
    llm_quiz_check: bool = False,
    episode_id: str | None = None,
) -> dict:
    rng = random.Random(seed)
    states = {s.id: LearnerState.from_profile(s) for s in students}
    by_id = {s.id: s for s in students}
    initial = {sid: st.snapshot() for sid, st in states.items()}
    pre_quiz = {sid: sample_quiz(st, lesson, rng) for sid, st in states.items()}

    turns: list[dict] = []
    calls = 0
    parse_failures = 0
    teacher_streak = 0
    last_student: str | None = None
    ended_by = "max_turns"
    hands: dict[str, dict] = {}  # student id -> {"objective", "raised_at"} (teacher-turn count)
    teacher_turns_done = 0

    error: str | None = None
    try:
        while len(turns) < max_turns:
            # ---- hands the teacher can see now (older ones are lowered)
            lowered = [sid for sid, h in hands.items() if teacher_turns_done - h["raised_at"] >= HAND_TTL]
            for sid in lowered:
                del hands[sid]
            visible = sorted(hands, key=lambda sid: (hands[sid]["raised_at"], sid))

            # ---- teacher turn
            call = teacher_turn(teacher_llm, lesson, teacher_cfg, students, turns, max_turns - len(turns),
                                hands=[by_id[sid].name for sid in visible])
            calls += call.attempts
            if call.obj is None:
                parse_failures += 1
                t = normalize_teacher({"say": call.raw.strip()}, lesson, students)
            else:
                t = normalize_teacher(call.obj, lesson, students)
            if not t["say"]:
                ended_by = "empty_teacher_turn"
                break
            move = TeacherMove(t["move"], t["targets"], t["misconception_target"], t["addressed"])
            events = {sid: apply_teacher_move(states[sid], by_id[sid], move, lesson, rng) for sid in states}
            teacher_turns_done += 1
            for sid in lowered:
                events[sid].append({"type": "lowered_hand"})
            for sid in list(hands):
                if not states[sid].attended_last:  # drifted off: forgets the question
                    del hands[sid]
                    events[sid].append({"type": "lowered_hand"})
            for sid in states:
                if sid in hands:
                    continue
                objective = maybe_raise_hand(states[sid], by_id[sid], move, lesson, rng)
                if objective:
                    hands[sid] = {"objective": objective, "raised_at": teacher_turns_done}
                    events[sid].append({"type": "raised_hand", "objective": objective})
            turns.append(
                {
                    "idx": len(turns),
                    "speaker": "teacher",
                    "role": "teacher",
                    "name": teacher_cfg.name,
                    "text": t["say"],
                    "labels": {k: t[k] for k in ("move", "targets", "misconception_target", "addressed", "end_lesson")}
                    | {
                        "next_speaker_raw": t["next_speaker_raw"],
                        "hands_raised": [by_id[sid].name for sid in visible],
                        "called_on_hand": t["addressed"] in visible,
                    },
                    "events": events,
                    "state_after": {sid: st.snapshot() for sid, st in states.items()},
                    "llm": _llm_meta(call),
                }
            )
            teacher_streak += 1
            if t["end_lesson"]:
                ended_by = "teacher"
                break
            if len(turns) >= max_turns:
                break

            # ---- who speaks next, and whether it is a raised-hand question
            responder = t["addressed"]
            plan = None
            from_hand = False
            if responder is not None:
                if responder in visible:  # the teacher called on a hand it could see
                    plan = plan_question(states[responder], by_id[responder], hands[responder]["objective"],
                                         lesson, rng, raised_hand=True)
                hands.pop(responder, None)
            else:
                if t["wants_floor"] and teacher_streak < MAX_TEACHER_STREAK:
                    continue
                if hands:
                    # Open floor: the earliest raised hand gets it. After a question they answer it;
                    # otherwise they ask theirs.
                    responder = min(hands, key=lambda sid: (hands[sid]["raised_at"], sid))
                    h = hands.pop(responder)
                    from_hand = True
                    if move.move not in QUESTION_MOVES:
                        plan = plan_question(states[responder], by_id[responder], h["objective"], lesson, rng,
                                             raised_hand=True)
                else:
                    responder = _pick_responder(students, last_student, rng)

            # ---- student turn
            profile, state = by_id[responder], states[responder]
            if plan is None:
                plan = plan_student_turn(state, profile, move, lesson, rng)
                plan.raised_hand = from_hand
            scall = student_turn(
                student_llm, profile, state, plan, lesson, turns, teacher_cfg.name,
                temperature=student_cfg.temperature, max_tokens=student_cfg.max_tokens,
            )
            calls += scall.attempts
            if scall.obj is None:
                parse_failures += 1
                text = scall.raw.strip()
            else:
                text = str(scall.obj.get("say", "")).strip()
            sevents = apply_student_turn(state, plan)
            turns.append(
                {
                    "idx": len(turns),
                    "speaker": responder,
                    "role": "student",
                    "name": profile.name,
                    "text": text,
                    "labels": plan.to_dict(),
                    "events": {responder: sevents} if sevents else {},
                    "state_after": {sid: st.snapshot() for sid, st in states.items()},
                    "llm": _llm_meta(scall),
                }
            )
            teacher_streak = 0
            last_student = responder
    except LLMError as e:
        # Keep what was generated; the record says it is incomplete.
        error, ended_by = str(e), "llm_error"

    post_quiz = {sid: sample_quiz(st, lesson, rng) for sid, st in states.items()}
    llm_quiz_results = None
    if llm_quiz_check and error is None:
        llm_quiz_results = {}
        for s in students:
            try:
                res, meta = llm_quiz(
                    student_llm, s, states[s.id], lesson,
                    temperature=0.2, max_tokens=student_cfg.max_tokens,
                )
            except LLMError as e:
                # The lesson itself is intact; only this optional fidelity check is missing.
                llm_quiz_results[s.id] = {"error": str(e)}
                continue
            calls += meta["calls"]
            llm_quiz_results[s.id] = res | {"meta": meta}

    final = {sid: st.snapshot() for sid, st in states.items()}
    return {
        "schema_version": SCHEMA_VERSION,
        "teachsim_version": __version__,
        "episode_id": episode_id or f"{lesson.id}__{teacher_cfg.strategy}__seed{seed}",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "lesson": {"id": lesson.id, "topic": lesson.topic},
        "teacher": {"name": teacher_cfg.name, "strategy": teacher_cfg.strategy, "model": teacher_llm.model,
                    "knows_misconception_catalog": teacher_cfg.knows_misconception_catalog},
        "student_model": student_llm.model,
        "students": [s.to_dict() for s in students],
        "initial_state": initial,
        "pre_quiz": pre_quiz,
        "turns": turns,
        "final_state": final,
        "post_quiz": post_quiz,
        "llm_quiz": llm_quiz_results,
        "complete": error is None,
        "error": error,
        "summary": _summary(students, initial, final, pre_quiz, post_quiz, llm_quiz_results, turns, calls,
                            parse_failures, ended_by),
    }


def _pick_responder(students: list[StudentProfile], last: str | None, rng: random.Random) -> str:
    weights = [s.talkativeness * (0.3 if s.id == last and len(students) > 1 else 1.0) for s in students]
    return rng.choices([s.id for s in students], weights=weights, k=1)[0]


def _llm_meta(call) -> dict:
    return {"model": call.model, "attempts": call.attempts, "parsed": call.obj is not None,
            "latency_s": round(call.latency_s, 2), "usage": call.usage}


def _summary(students, initial, final, pre, post, llmq, turns, calls, parse_failures, ended_by) -> dict:
    per = {}
    for s in students:
        m0, m1 = initial[s.id]["mastery"], final[s.id]["mastery"]
        per[s.id] = {
            "name": s.name,
            "archetype": s.archetype,
            "pre_score": pre[s.id]["score"],
            "post_score": post[s.id]["score"],
            "mean_mastery_before": round(sum(m0.values()) / len(m0), 3),
            "mean_mastery_after": round(sum(m1.values()) / len(m1), 3),
            "misconceptions_before": initial[s.id]["misconceptions"],
            "misconceptions_after": final[s.id]["misconceptions"],
            "turns_spoken": sum(t["speaker"] == s.id for t in turns),
            "hands_raised": sum(
                e["type"] == "raised_hand" for t in turns for e in t["events"].get(s.id, [])
            ),
            "questions_asked": sum(
                t["speaker"] == s.id and t["labels"].get("intent") == "question" for t in turns
            ),
        }
        if llmq and "score" in llmq.get(s.id, {}):
            per[s.id]["llm_quiz_score"] = llmq[s.id]["score"]
            agree = [
                llmq[s.id]["answers"][q]["choice"] == post[s.id]["answers"][q]["choice"] for q in post[s.id]["answers"]
            ]
            per[s.id]["llm_vs_state_agreement"] = round(sum(agree) / len(agree), 3) if agree else None
    return {
        "n_turns": len(turns),
        "teacher_turns": sum(t["role"] == "teacher" for t in turns),
        "llm_calls": calls,
        "parse_failures": parse_failures,
        "ended_by": ended_by,
        "students": per,
    }
