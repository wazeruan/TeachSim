import json
import random
from pathlib import Path

import pytest

from teachsim.agents import TeacherConfig, normalize_teacher
from teachsim.episode import run_episode
from teachsim.export import export
from teachsim.fake import fake_student, fake_teacher
from teachsim.lesson import LessonError, lesson_from_dict, load_lesson
from teachsim.llm import JSONParseError, ScriptedLLM, chat_json, parse_json
from teachsim.profiles import make_class, make_student
from teachsim.quiz import sample_quiz
from teachsim.state import (
    LearnerState,
    StudentPlan,
    TeacherMove,
    apply_student_turn,
    apply_teacher_move,
    plan_student_turn,
)

LESSON_PATH = Path(__file__).parent.parent / "lessons" / "pythagorean.yaml"


@pytest.fixture
def lesson():
    return load_lesson(LESSON_PATH)


# ---------- JSON recovery


@pytest.mark.parametrize(
    "text",
    [
        '{"say": "hi", "n": 1}',
        '```json\n{"say": "hi", "n": 1}\n```',
        'Sure! Here you go: {"say": "hi", "n": 1} hope that helps',
        '{"say": "hi", "n": 1}\n{"other": 2}',
    ],
)
def test_parse_json_variants(text):
    assert parse_json(text) == {"say": "hi", "n": 1}


def test_parse_json_braces_inside_strings():
    assert parse_json('x {"say": "use {curly} and \\"quotes\\""} y') == {"say": 'use {curly} and "quotes"'}


def test_parse_json_failure():
    with pytest.raises(JSONParseError):
        parse_json("no json here {broken")


def test_chat_json_retries_then_succeeds():
    llm = ScriptedLLM(["not json", '{"say": "ok"}'])
    call = chat_json(llm, [{"role": "user", "content": "go"}], ("say",), temperature=0, max_tokens=10)
    assert call.obj == {"say": "ok"} and call.attempts == 2
    assert "not valid JSON" in llm.calls[1][-1]["content"]


def test_chat_json_gives_up():
    llm = ScriptedLLM(['{"wrong": 1}'])
    call = chat_json(llm, [{"role": "user", "content": "go"}], ("say",), temperature=0, max_tokens=10)
    assert call.obj is None and call.attempts == 2


# ---------- lessons


def test_lesson_loads(lesson):
    assert [o.id for o in lesson.objectives] == ["o1", "o2", "o3", "o4"]
    assert lesson.misconception("m2").objective == "o2"


def test_lesson_rejects_bad_reference():
    with pytest.raises(LessonError):
        lesson_from_dict(
            {
                "id": "x",
                "topic": "t",
                "objectives": [{"id": "o1", "description": "d"}],
                "misconceptions": [{"id": "m1", "objective": "o9", "belief": "b", "correction": "c"}],
            }
        )


def test_lesson_rejects_distractor_equal_to_answer():
    with pytest.raises(LessonError):
        lesson_from_dict(
            {
                "id": "x",
                "topic": "t",
                "objectives": [{"id": "o1", "description": "d"}],
                "misconceptions": [{"id": "m1", "objective": "o1", "belief": "b", "correction": "c"}],
                "quiz": [{"id": "q1", "objective": "o1", "question": "?", "choices": ["a", "b"], "answer": 0,
                          "distractors": {"m1": 0}}],
            }
        )


# ---------- profiles and state


def test_misconception_caps_prior(lesson):
    s = make_student("overconfident", lesson, random.Random(1), sid="s1", name="A", misconceptions=["m2"])
    assert s.prior_mastery["o2"] <= 0.3
    assert s.misconceptions == ["m2"]


def test_make_class_is_deterministic(lesson):
    a = make_class(["struggling", "passive"], lesson, random.Random(5))
    b = make_class(["struggling", "passive"], lesson, random.Random(5))
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]


def test_unknown_archetype(lesson):
    with pytest.raises(ValueError):
        make_student("genius", lesson, random.Random(0), sid="s1", name="A")


def _student(lesson, **over):
    s = make_student("struggling", lesson, random.Random(0), sid="s1", name="A", misconceptions=[])
    for k, v in over.items():
        setattr(s, k, v)
    return s


def test_addressed_student_always_attends_and_learns(lesson):
    s = _student(lesson, engagement=0.0)
    st = LearnerState({"o1": 0.2, "o2": 0.2, "o3": 0.2, "o4": 0.2}, set())
    ev = apply_teacher_move(st, s, TeacherMove("explain", ["o1"], None, "s1"), lesson, random.Random(0))
    assert st.mastery["o1"] > 0.2 and ev[0]["type"] == "learned"


def test_unaddressed_disengaged_student_misses(lesson):
    s = _student(lesson, engagement=0.0)
    st = LearnerState({"o1": 0.2, "o2": 0.2, "o3": 0.2, "o4": 0.2}, set())
    ev = apply_teacher_move(st, s, TeacherMove("explain", ["o1"], None, None), lesson, random.Random(0))
    assert ev == [{"type": "missed_turn"}] and st.mastery["o1"] == 0.2 and not st.attended_last


def test_misconception_slows_learning(lesson):
    s = _student(lesson)
    free = LearnerState({"o2": 0.2, "o1": 0, "o3": 0, "o4": 0}, set())
    stuck = LearnerState({"o2": 0.2, "o1": 0, "o3": 0, "o4": 0}, {"m2"})
    move = TeacherMove("explain", ["o2"], None, "s1")
    apply_teacher_move(free, s, move, lesson, random.Random(0))
    apply_teacher_move(stuck, s, move, lesson, random.Random(0))
    assert (stuck.mastery["o2"] - 0.2) == pytest.approx(0.3 * (free.mastery["o2"] - 0.2))


def test_misconception_resolution_depends_on_resistance(lesson):
    move = TeacherMove("correct_misconception", ["o2"], "m2", "s1")
    easy = LearnerState({"o1": 0, "o2": 0, "o3": 0, "o4": 0}, {"m2"})
    apply_teacher_move(easy, _student(lesson, resistance=0.0), move, lesson, random.Random(0))
    assert "m2" not in easy.misconceptions
    hard = LearnerState({"o1": 0, "o2": 0, "o3": 0, "o4": 0}, {"m2"})
    apply_teacher_move(hard, _student(lesson, resistance=1.0), move, lesson, random.Random(0))
    assert "m2" in hard.misconceptions


def test_plan_expresses_held_misconception(lesson):
    s = _student(lesson)
    st = LearnerState({"o1": 0.9, "o2": 0.9, "o3": 0.9, "o4": 0.9}, {"m2"})
    move = TeacherMove("ask_question", ["o2"], None, "s1")
    plans = [plan_student_turn(st, s, move, lesson, random.Random(i)) for i in range(200)]
    wrong = [p for p in plans if p.misconception == "m2" and p.correct is False]
    assert 0.7 < len(wrong) / 200 < 0.9  # 0.8 by design


def test_plan_correctness_tracks_mastery(lesson):
    s = _student(lesson)
    move = TeacherMove("ask_question", ["o1"], None, "s1")
    hi = LearnerState({"o1": 1.0, "o2": 0, "o3": 0, "o4": 0}, set())
    lo = LearnerState({"o1": 0.0, "o2": 0, "o3": 0, "o4": 0}, set())
    rate = lambda st: sum(plan_student_turn(st, s, move, lesson, random.Random(i)).correct for i in range(400)) / 400
    assert rate(hi) > 0.85 and rate(lo) < 0.2


def test_inattentive_student_is_confused(lesson):
    st = LearnerState({"o1": 1.0, "o2": 1, "o3": 1, "o4": 1}, set(), attended_last=False)
    plan = plan_student_turn(st, _student(lesson), TeacherMove("ask_question", ["o1"], None, None), lesson,
                             random.Random(0))
    assert plan.intent == "confusion" and not plan.attended


def test_correct_answer_gives_practice_gain():
    st = LearnerState({"o1": 0.5}, set())
    ev = apply_student_turn(st, StudentPlan("answer", "o1", correct=True))
    assert st.mastery["o1"] > 0.5 and ev[0]["type"] == "practice"


# ---------- quiz


def test_quiz_perfect_mastery(lesson):
    st = LearnerState({o.id: 1.0 for o in lesson.objectives}, set())
    assert sample_quiz(st, lesson, random.Random(0))["score"] == 1.0


def test_quiz_misconception_picks_distractor(lesson):
    st = LearnerState({o.id: 1.0 for o in lesson.objectives}, {"m2"})
    picks = [sample_quiz(st, lesson, random.Random(i))["answers"]["q2"] for i in range(200)]
    hit = sum(p["choice"] == 0 and p["misconception"] == "m2" for p in picks)
    assert 0.75 < hit / 200 < 0.95


# ---------- teacher normalization


def test_normalize_teacher_drops_unknown_ids(lesson):
    students = make_class(["passive", "struggling"], lesson, random.Random(0))
    t = normalize_teacher(
        {"say": " hi ", "move": "dance", "targets": ["o1", "zz"], "misconception_target": "m99",
         "next_speaker": f"{students[1].name}?"},
        lesson, students,
    )
    assert t == {
        "say": "hi", "move": "explain", "targets": ["o1"], "misconception_target": None,
        "next_speaker_raw": f"{students[1].name}?", "addressed": students[1].id, "wants_floor": False,
        "end_lesson": False,
    }


# ---------- full episode + export


def _episode(lesson, seed=3, **kw):
    students = make_class(["struggling", "overconfident", "curious_advanced"], lesson, random.Random(seed))
    t = fake_teacher([o.id for o in lesson.objectives], [m.id for m in lesson.misconceptions],
                     [s.name for s in students])
    return run_episode(lesson, students, t, fake_student(), teacher_cfg=TeacherConfig(strategy="socratic"),
                       seed=seed, **kw)


def test_episode_record(lesson):
    ep = _episode(lesson, llm_quiz_check=True)
    json.dumps(ep)  # serializable
    assert ep["summary"]["ended_by"] == "teacher"
    assert ep["turns"][0]["role"] == "teacher"
    assert [t["idx"] for t in ep["turns"]] == list(range(len(ep["turns"])))
    # one call per turn plus one llm quiz call per student
    assert ep["summary"]["llm_calls"] == len(ep["turns"]) + 3
    for t in ep["turns"]:
        assert set(t["state_after"]) == {"s1", "s2", "s3"}
        if t["role"] == "student":
            assert t["labels"]["intent"]


def test_mastery_never_decreases(lesson):
    ep = _episode(lesson, seed=11)
    prev = ep["initial_state"]
    for t in ep["turns"]:
        for sid, st in t["state_after"].items():
            for oid, m in st["mastery"].items():
                assert m >= prev[sid]["mastery"][oid] - 1e-9
            assert set(st["misconceptions"]) <= set(prev[sid]["misconceptions"])
        prev = t["state_after"]


def test_episode_is_deterministic(lesson):
    a, b = _episode(lesson, seed=4), _episode(lesson, seed=4)
    for ep in (a, b):
        ep.pop("created_at")
    assert a == b


def test_max_turns_respected(lesson):
    ep = _episode(lesson, max_turns=3)
    assert len(ep["turns"]) == 3 and ep["summary"]["ended_by"] == "max_turns"


def test_export_formats(lesson):
    ep = _episode(lesson)
    teacher = list(export([ep], "teacher_sft"))
    student = list(export([ep], "student_sft"))
    assert len(teacher) == ep["summary"]["teacher_turns"]
    assert len(student) == ep["summary"]["n_turns"] - ep["summary"]["teacher_turns"]
    first = teacher[0]["messages"]
    assert first[-1]["role"] == "assistant" and "not started" in first[1]["content"]
    # hidden state stays out of the teacher's input
    assert "mastery" not in json.dumps(teacher[1]["messages"])


# ---------- failures and fallbacks


class _Boom:
    model = "boom"

    def chat(self, messages, *, temperature, max_tokens):
        from teachsim.llm import LLMError

        raise LLMError("throttled")


def test_fallback_llm_uses_next_model():
    from teachsim.llm import FallbackLLM

    llm = FallbackLLM([_Boom(), ScriptedLLM(['{"say": "ok"}'], model="backup")])
    call = chat_json(llm, [{"role": "user", "content": "go"}], ("say",), temperature=0, max_tokens=10)
    assert call.obj == {"say": "ok"} and call.model == "backup"


def test_fallback_llm_all_fail():
    from teachsim.llm import FallbackLLM, LLMError

    with pytest.raises(LLMError, match="all models failed"):
        FallbackLLM([_Boom(), _Boom()]).chat([], temperature=0, max_tokens=1)


def test_episode_keeps_partial_turns_on_error(lesson):
    students = make_class(["passive"], lesson, random.Random(0))
    teacher = fake_teacher(["o1"], ["m1"], [students[0].name])
    ep = run_episode(lesson, students, teacher, _Boom(), teacher_cfg=TeacherConfig(), seed=0, llm_quiz_check=True)
    assert not ep["complete"] and ep["summary"]["ended_by"] == "llm_error"
    assert len(ep["turns"]) == 1 and ep["turns"][0]["role"] == "teacher"
    assert ep["llm_quiz"] is None and "throttled" in ep["error"]


def test_config_fallback_chain(tmp_path, monkeypatch):
    from teachsim.config import build_llms, load_config
    from teachsim.llm import FallbackLLM

    monkeypatch.setenv("TS_TEST_KEY", "x")
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        "backends:\n  b: {base_url: 'http://127.0.0.1:9/v1', api_key_env: TS_TEST_KEY}\n"
        "roles:\n  teacher: {backend: b, model: m1, fallbacks: [m2]}\n  student: {backend: b, model: m1}\n"
    )
    llms = build_llms(load_config(cfg_file))
    assert isinstance(llms["teacher"], FallbackLLM) and llms["student"].model == "m1"
    assert llms["teacher"]._llms[0] is llms["student"]  # same backend+model shares one client


def test_env_file_never_overrides(tmp_path, monkeypatch):
    from teachsim.config import load_env_file

    monkeypatch.setenv("TS_A", "keep")
    monkeypatch.delenv("TS_B", raising=False)
    f = tmp_path / ".env"
    f.write_text("# c\nTS_A=new\nexport TS_B='v'\nEMPTY=\n")
    assert load_env_file(f) == ["TS_B"]
    import os

    assert os.environ["TS_A"] == "keep" and os.environ["TS_B"] == "v"


def test_question_hinges_on_weakest_target(lesson):
    s = _student(lesson)
    st = LearnerState({"o1": 1.0, "o2": 0.0, "o3": 0.5, "o4": 0.5}, set())
    plan = plan_student_turn(st, s, TeacherMove("ask_question", ["o1", "o2"], None, "s1"), lesson, random.Random(0))
    assert plan.objective == "o2"


def test_question_hinges_on_probed_misconception(lesson):
    s = _student(lesson)
    st = LearnerState({"o1": 0.0, "o2": 0.9, "o3": 0.5, "o4": 0.5}, {"m2"})
    move = TeacherMove("ask_question", ["o1", "o2"], "m2", "s1")
    plans = [plan_student_turn(st, s, move, lesson, random.Random(i)) for i in range(50)]
    assert all(p.objective == "o2" for p in plans)
    assert any(p.misconception == "m2" for p in plans)


def test_questions_teach_less_than_explanations(lesson):
    s = _student(lesson)
    gains = {}
    for mv in ("explain", "ask_question"):
        st = LearnerState({"o1": 0.2, "o2": 0, "o3": 0, "o4": 0}, set())
        apply_teacher_move(st, s, TeacherMove(mv, ["o1"], None, "s1"), lesson, random.Random(0))
        gains[mv] = st.mastery["o1"] - 0.2
    assert gains["ask_question"] == pytest.approx(0.4 * gains["explain"])


def test_reaction_carries_held_belief(lesson):
    s = _student(lesson, resistance=0.0)  # never challenges
    st = LearnerState({"o1": 0.6, "o2": 0, "o3": 0, "o4": 0}, {"m1"})
    plans = [plan_student_turn(st, s, TeacherMove("explain", ["o1"], None, "s1"), lesson, random.Random(i))
             for i in range(30)]
    assert all(p.misconception == "m1" for p in plans)
    from teachsim.agents import plan_instruction

    assert "still believe" in plan_instruction(plans[0], lesson)


class _QuizBoom:
    model = "quizboom"

    def chat(self, messages, *, temperature, max_tokens):
        from teachsim.llm import LLMError, LLMResult

        if "Quiz:" in messages[-1]["content"]:
            raise LLMError("quiz throttled")
        return LLMResult(text='{"say": "ok"}', model=self.model, latency_s=0.0)


def test_llm_quiz_failure_keeps_episode(lesson):
    students = make_class(["passive"], lesson, random.Random(0))
    teacher = fake_teacher(["o1"], ["m1"], [students[0].name])
    ep = run_episode(lesson, students, teacher, _QuizBoom(), teacher_cfg=TeacherConfig(), seed=0, llm_quiz_check=True)
    assert ep["complete"] and ep["turns"]
    assert "quiz throttled" in ep["llm_quiz"]["s1"]["error"]
    assert "llm_quiz_score" not in ep["summary"]["students"]["s1"]


def test_fake_student_does_not_leak_plan(lesson):
    ep = _episode(lesson)
    texts = " ".join(t["text"] for t in ep["turns"] if t["role"] == "student")
    assert "belief" not in texts and "mistake" not in texts


def test_cli_rejects_bad_lesson_and_empty_mix(tmp_path, capsys):
    from teachsim.cli import main

    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\ntopic: t\nobjectives: [{id: o1, description: d}]\n"
                   "misconceptions: [{id: m1, objective: o9, belief: b, correction: c}]\n")
    assert main(["run", "--offline", "--lesson", str(bad), "--out", str(tmp_path / "o.jsonl")]) == 2
    assert "cannot load lesson" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        main(["sweep", "--offline", "--lesson", str(LESSON_PATH), "--mixes", " ; ", "--out", str(tmp_path / "o.jsonl")])
    assert e.value.code == 2


# ---------- hand-raising, student questions, answer labels


def _typed(lesson, archetype, **over):
    s = make_student(archetype, lesson, random.Random(0), sid="s1", name="A", misconceptions=[])
    for k, v in over.items():
        setattr(s, k, v)
    return s


def _hand_rate(lesson, archetype, mastery, n=2000):
    from teachsim.state import maybe_raise_hand

    s = _typed(lesson, archetype)
    move = TeacherMove("explain", ["o1"], None, "other")
    hits = 0
    for i in range(n):
        st = LearnerState({"o1": mastery, "o2": 0, "o3": 0, "o4": 0}, set())
        hits += maybe_raise_hand(st, s, move, lesson, random.Random(i)) is not None
    return hits / n


def test_hand_raise_rates_follow_archetype(lesson):
    # struggling: 0.3 * (0.5 + 1 - 0) = 0.45 when lost; passive: 0.03 * 1.5 = 0.045
    assert abs(_hand_rate(lesson, "struggling", 0.0) - 0.45) < 0.04
    assert _hand_rate(lesson, "passive", 0.0) < 0.07
    # confusion-driven asks less as mastery rises; curiosity-driven asks more
    assert _hand_rate(lesson, "struggling", 1.0) < _hand_rate(lesson, "struggling", 0.0)
    assert _hand_rate(lesson, "curious_advanced", 1.0) > _hand_rate(lesson, "curious_advanced", 0.0)


def test_no_hand_when_addressed_or_inattentive(lesson):
    from teachsim.state import maybe_raise_hand

    s = _typed(lesson, "struggling", hand_raise=10.0)
    st = LearnerState({"o1": 0, "o2": 0, "o3": 0, "o4": 0}, set())
    assert maybe_raise_hand(st, s, TeacherMove("explain", ["o1"], None, "s1"), lesson, random.Random(0)) is None
    st.attended_last = False
    assert maybe_raise_hand(st, s, TeacherMove("explain", ["o1"], None, None), lesson, random.Random(0)) is None
    st.attended_last = True
    assert maybe_raise_hand(st, s, TeacherMove("explain", [], None, None), lesson, random.Random(0)) is None


def test_question_types(lesson):
    from teachsim.state import plan_question

    over = _typed(lesson, "overconfident")
    st = LearnerState({"o1": 0.9, "o2": 0.2, "o3": 0, "o4": 0}, {"m2"})
    for i in range(20):
        p = plan_question(st, over, "o2", lesson, random.Random(i), raised_hand=True)
        assert (p.intent, p.question_type, p.misconception, p.raised_hand) == ("question", "leading", "m2", True)
    shy = _typed(lesson, "passive")
    assert plan_question(st, shy, "o3", lesson, random.Random(0)).question_type == "clarification"
    assert plan_question(st, shy, "o1", lesson, random.Random(0)).question_type == "extension"


def test_wrong_answer_by_believer_always_labels_belief(lesson):
    from teachsim.state import plan_answer

    st = LearnerState({"o1": 0.0, "o2": 0.0, "o3": 0, "o4": 0}, {"m2"})
    plans = [plan_answer(st, "o2", lesson, random.Random(i)) for i in range(500)]
    assert all(p.misconception == "m2" for p in plans if p.correct is False)
    assert any(p.correct for p in plans)  # 20% branch can still be right sometimes


def test_teacher_prompt_shows_hands(lesson):
    from teachsim.agents import teacher_messages

    students = make_class(["passive", "struggling"], lesson, random.Random(0))
    with_hands = teacher_messages(lesson, TeacherConfig(), students, [], 5, [students[0].name])
    assert f"Hands raised: {students[0].name}" in with_hands[1]["content"]
    assert "Hands raised" not in teacher_messages(lesson, TeacherConfig(), students, [], 5, [])[1]["content"]


def test_episode_hand_invariants(lesson):
    from teachsim.episode import HAND_TTL

    for seed in range(12):
        ep = _episode(lesson, seed=seed, max_turns=16)
        names = {s["id"]: s["name"] for s in ep["students"]}
        up: dict[str, int] = {}  # name -> teacher-turn number when raised
        k = 0
        for i, t in enumerate(ep["turns"]):
            if t["role"] == "teacher":
                # what the teacher saw = hands up before this turn, within TTL
                for n in [n for n, r in up.items() if k - r >= HAND_TTL]:
                    del up[n]
                assert sorted(t["labels"]["hands_raised"]) == sorted(up)
                assert t["labels"]["called_on_hand"] == (t["labels"]["addressed"] is not None
                                                        and names[t["labels"]["addressed"]] in up)
                k += 1
                for sid, evs in t["events"].items():
                    if any(e["type"] == "raised_hand" for e in evs):
                        assert names[sid] not in up
                        up[names[sid]] = k
            else:
                if ep["turns"][i - 1]["labels"]["called_on_hand"]:
                    assert t["labels"]["intent"] == "question" and t["labels"]["raised_hand"]
                if t["labels"]["raised_hand"]:
                    assert t["name"] in up
                up.pop(t["name"], None)


def test_open_floor_goes_to_raised_hand(lesson):
    students = make_class(["struggling", "passive"], lesson, random.Random(0))

    def teacher(messages):
        hands = "Hands raised" in messages[-1]["content"]
        return json.dumps({"say": "x", "move": "explain", "targets": ["o3"], "misconception_target": None,
                           "next_speaker": "anyone" if hands else students[1].name, "end_lesson": False})

    import teachsim.profiles as P  # force hands up via the archetype table

    orig = P.ARCHETYPES["struggling"]
    P.ARCHETYPES["struggling"] = P.Archetype(**{**orig.__dict__, "hand_raise": 10.0})
    try:
        ep = run_episode(lesson, students, ScriptedLLM(teacher), fake_student(), teacher_cfg=TeacherConfig(),
                         seed=1, max_turns=4)
    finally:
        P.ARCHETYPES["struggling"] = orig
    q = ep["turns"][3]
    assert ep["turns"][2]["labels"]["hands_raised"] == [students[0].name]
    assert q["speaker"] == students[0].id and q["labels"]["intent"] == "question" and q["labels"]["raised_hand"]


def test_export_includes_hands(lesson):
    ep = _episode(lesson, seed=3)
    exs = list(export([ep], "teacher_sft"))
    shown = [t for t in ep["turns"] if t["role"] == "teacher" and t["labels"]["hands_raised"]]
    assert shown, "fixture should raise at least one hand"
    assert sum("Hands raised:" in e["messages"][1]["content"] for e in exs) == len(shown)


def test_export_episodes_json(lesson, tmp_path):
    from teachsim.cli import main

    out = tmp_path / "eps.jsonl"
    main(["run", "--offline", "--lesson", str(LESSON_PATH), "--episodes", "2", "--out", str(out)])
    js = tmp_path / "eps.json"
    assert main(["export", "--in", str(out), "--format", "episodes", "--json", "--out", str(js)]) == 0
    data = json.loads(js.read_text())
    assert isinstance(data, list) and len(data) == 2 and data[0]["schema_version"] == 2


def test_missing_a_turn_lowers_hand(lesson):
    seen = 0
    for seed in range(40):
        ep = _episode(lesson, seed=seed, max_turns=16)
        for i, t in enumerate(ep["turns"]):
            if t["role"] == "student" and t["labels"]["raised_hand"]:
                assert t["labels"]["attended"], "a raised-hand turn must come from an attending student"
            for sid, evs in t["events"].items():
                types = [e["type"] for e in evs]
                if "missed_turn" in types:
                    seen += 1
                    nxt = [u for u in ep["turns"][i + 1:] if u["role"] == "teacher"]
                    if nxt:
                        names = {s["id"]: s["name"] for s in ep["students"]}
                        assert names[sid] not in nxt[0]["labels"]["hands_raised"]
    assert seen
