"""Command line: run / sweep episodes, export training data, list archetypes."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import yaml

from .agents import STRATEGIES, TeacherConfig
from .config import build_llms, load_config, load_env_file, role_settings
from .episode import StudentModelConfig, run_episode
from .export import FORMATS, export, read_episodes
from .fake import fake_student, fake_teacher
from .lesson import LessonError, load_lesson
from .llm import LLMError
from .profiles import ARCHETYPES, make_class


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="teachsim", description="Simulated classrooms -> teaching data.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def episode_args(sp):
        sp.add_argument("--config", default="configs/openrouter.yaml", help="backend/model config YAML")
        sp.add_argument("--lesson", required=True, help="lesson YAML")
        sp.add_argument("--out", required=True, help="episodes JSONL (appended)")
        sp.add_argument("--max-turns", type=int, default=12, help="teacher+student turns per episode")
        sp.add_argument("--seed", type=int, default=0, help="first seed")
        sp.add_argument("--env-file", help="KEY=VALUE file to load API keys from (default: ./.env if present)")
        sp.add_argument("--llm-quiz", action="store_true", help="also have each student take the quiz via the "
                        "model, to measure how faithfully it plays the hidden state (+1 call per student)")
        sp.add_argument("--no-catalog", action="store_true", help="hide the misconception catalog from the teacher")
        sp.add_argument("--offline", action="store_true", help="use built-in fake models (no API calls)")

    r = sub.add_parser("run", help="run N episodes of one teacher strategy and one class mix")
    episode_args(r)
    r.add_argument("--strategy", default="direct", choices=sorted(STRATEGIES))
    r.add_argument("--students", default="struggling,overconfident", help="comma-separated archetypes")
    r.add_argument("--episodes", type=int, default=1)

    s = sub.add_parser("sweep", help="run every strategy x class mix combination")
    episode_args(s)
    s.add_argument("--strategies", default=",".join(sorted(STRATEGIES)))
    s.add_argument("--mixes", required=True, help='class mixes separated by ";", e.g. "struggling,passive;curious_advanced"')
    s.add_argument("--episodes-per", type=int, default=1)

    e = sub.add_parser("export", help="convert episodes into chat-format training JSONL")
    e.add_argument("--in", dest="inp", required=True)
    e.add_argument("--format", required=True, choices=FORMATS)
    e.add_argument("--out", required=True)
    e.add_argument("--json", action="store_true", help="write one indented JSON array instead of JSONL")

    sub.add_parser("archetypes", help="list student archetypes")

    args = p.parse_args(argv)
    if args.cmd == "archetypes":
        for a in ARCHETYPES.values():
            print(f"{a.name:17} prior={a.prior} engage={a.engagement} lr={a.learning_rate} "
                  f"resist={a.resistance} misconceptions={a.n_misconceptions}\n  {a.style}")
        return 0
    if args.cmd == "export":
        items = export(read_episodes(args.inp), args.format)
        with open(args.out, "w", encoding="utf-8") as f:
            if args.json:
                items = list(items)
                json.dump(items, f, ensure_ascii=False, indent=2)
                n = len(items)
            else:
                n = 0
                for ex in items:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    n += 1
        print(f"wrote {n} {'episodes' if args.format == 'episodes' else 'examples'} to {args.out}")
        return 0

    if args.cmd == "run":
        jobs = [(args.strategy, _mix(args.students))] * args.episodes
    else:
        mixes = [_mix(m) for m in args.mixes.split(";") if m.strip()]
        strategies = _csv(args.strategies)
        if not mixes or not strategies:
            p.error("--mixes and --strategies must each name at least one entry")
        combos = list(itertools.product(strategies, mixes))
        jobs = [c for c in combos for _ in range(args.episodes_per)]
    for strat, _ in jobs:
        if strat not in STRATEGIES:
            p.error(f"unknown strategy {strat!r}")
    return _run_jobs(args, jobs)


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _mix(s: str) -> list[str]:
    mix = _csv(s)
    bad = [a for a in mix if a not in ARCHETYPES]
    if bad or not mix:
        raise SystemExit(f"unknown archetypes {bad}; choose from {sorted(ARCHETYPES)}")
    return mix


def _run_jobs(args, jobs: list[tuple[str, list[str]]]) -> int:
    try:
        lesson = load_lesson(args.lesson)
    except (OSError, LessonError, yaml.YAMLError) as e:
        print(f"error: cannot load lesson {args.lesson}: {e}", file=sys.stderr)
        return 2
    cfg = None
    if not args.offline:
        env_file = args.env_file or (".env" if Path(".env").exists() else None)
        if env_file:
            names = load_env_file(env_file)
            if names:
                print(f"loaded {', '.join(names)} from {env_file}", file=sys.stderr)
        cfg = load_config(args.config)
        try:
            llms = build_llms(cfg)
        except LLMError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i, (strategy, mix) in enumerate(jobs):
        seed = args.seed + i
        students = make_class(mix, lesson, random.Random(seed * 7919 + 1))
        if args.offline:
            llms = {
                "teacher": fake_teacher([o.id for o in lesson.objectives], [m.id for m in lesson.misconceptions],
                                        [s.name for s in students]),
                "student": fake_student(),
            }
            tset, sset = {}, {}
        else:
            tset, sset = role_settings(cfg, "teacher"), role_settings(cfg, "student")
        tcfg = TeacherConfig(strategy=strategy, knows_misconception_catalog=not args.no_catalog, **tset)
        eid = f"{lesson.id}__{strategy}__{'+'.join(mix)}__seed{seed}"
        try:
            ep = run_episode(
                lesson, students, llms["teacher"], llms["student"],
                teacher_cfg=tcfg, student_cfg=StudentModelConfig(**sset),
                seed=seed, max_turns=args.max_turns, llm_quiz_check=args.llm_quiz, episode_id=eid,
            )
        except LLMError as e:
            failed += 1
            print(f"[{i + 1}/{len(jobs)}] {eid}: FAILED: {e}", file=sys.stderr)
            continue
        if not ep["complete"]:
            failed += 1
            kept = "partial episode kept" if ep["turns"] else "nothing to keep"
            print(f"[{i + 1}/{len(jobs)}] {eid}: INCOMPLETE after {len(ep['turns'])} turns ({kept}): {ep['error']}",
                  file=sys.stderr)
            if not ep["turns"]:
                continue
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        sm = ep["summary"]
        gains = ", ".join(
            f"{v['name']}({v['archetype']}) {v['pre_score']}->{v['post_score']}" for v in sm["students"].values()
        )
        print(f"[{i + 1}/{len(jobs)}] {eid}: {sm['n_turns']} turns, {sm['llm_calls']} calls, "
              f"ended_by={sm['ended_by']}, quiz {gains}")
    print(f"done: {len(jobs) - failed} complete episodes, {failed} failed or incomplete; output: {args.out}")
    return 1 if failed else 0
