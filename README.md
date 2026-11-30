# TeachSim

Simulated classrooms for generating teaching data. An LLM teacher runs a lesson with a group of
simulated students of different types, such as struggling, overconfident or passive. Each episode is
logged as JSONL with ground-truth labels.

The idea came from [OpenMAIC](https://github.com/THU-MAIC/OpenMAIC), but no code is taken from it.
OpenMAIC is a product for a human learner. TeachSim is the environment alone, with no UI, built for
generating data.

## Core idea: the simulator decides, the model only speaks

LLM "students" tend to understand everything at once. To prevent that, each student has a **hidden
state** that the simulator owns:

- **Mastery:** a number from 0 to 1 for each lesson objective.
- **Misconceptions:** a set of wrong beliefs the student currently holds.

```
teacher turn (LLM)     -> says something and labels it: move, target objectives, misconception targeted
  simulator            -> updates every student's hidden state (attention, learning, misconception resolution)
student turn
  simulator            -> plans the turn from the hidden state: intent, which objective, correct or not,
                          which misconception to express
  student LLM          -> only puts that plan into words, in the archetype's voice
end of episode         -> pre- and post-quiz sampled from the hidden state = learning outcome
```

Every student turn therefore carries a correctness label and a misconception label that were
decided before the text was written. Every episode ends with a learning-gain signal.

The `--llm-quiz` flag makes each student model take the quiz in character as well. It then reports
how often the model's answers match the hidden state, a check on how faithfully the model plays
the student.

### State update rules

The rules live in `src/teachsim/state.py`. Their constants are hand-set and have not been calibrated
against real classroom data.

**Attention.** A student always attends when the teacher addresses them. Otherwise they attend
with probability equal to their engagement.

**Learning.** When a student attends a teacher turn, the mastery of each targeted objective moves
up by a fraction of the remaining gap. The fraction is:

$$\Delta m = \mathrm{lr}\,(1-m)\cdot w_{\mathrm{move}}\cdot b$$

- $\mathrm{lr}$ is the student's learning rate and $m$ is the current mastery.
- $w_{\mathrm{move}}$ depends on the teacher's move: 1.0 for explain, worked example and correction;
  0.8 for feedback; 0.6 for a summary; 0.4 for a question.
- $b$ is 1.5 when the teacher addresses this student, otherwise 1.
- The gain is multiplied by 0.3 while the student holds a misconception about that objective.

**Resolving a misconception.** When the teacher targets a misconception the student holds, it is
resolved with this probability:

$$p_{\mathrm{resolve}} = (1-\mathrm{resistance})\cdot a$$

$a$ is 1 when the teacher addresses this student, otherwise 0.5.

**Answering a question.**
- If a misconception blocks the objective, the student expresses it with probability 0.8.
- Otherwise the answer is correct with this probability:

$$p_{\mathrm{correct}} = 0.1 + 0.85\,m$$

- A question that spans several objectives is graded on the student's weakest one, or on the
  objective tied to the misconception the teacher is probing.

**Reacting to an explanation.** If the student holds a misconception about the objective under
discussion, the plan carries it, so the student's reaction reflects that belief and the label says
so.

**Smaller rules.**
- A correct answer adds a small practice gain of $0.05\,(1-m)$.
- An objective blocked by a held misconception starts at a mastery of at most 0.3.
- An inattentive distracted student goes off-topic half the time; otherwise they ask for a repeat.
- When nobody is addressed, the next speaker is drawn by talkativeness, with the previous speaker
  weighted 0.3.

**Quiz.**
- A held misconception picks its matching distractor with probability 0.85.
- Otherwise the chance of a correct answer rises from guessing (1/number of choices) at $m=0$ to
  certainty at $m=1$.

## Student archetypes

Run `uv run teachsim archetypes` for the full list.

| archetype | prior mastery | engagement | learning rate | resistance | misconceptions |
|---|---|---|---|---|---|
| struggling | 0.15 | 0.8 | 0.2 | 0.5 | 2 |
| overconfident | 0.4 | 0.7 | 0.25 | 0.8 | 2 |
| passive | 0.3 | 0.55 | 0.2 | 0.5 | 1 |
| curious_advanced | 0.65 | 0.95 | 0.4 | 0.2 | 0 |
| distracted | 0.3 | 0.4 | 0.25 | 0.4 | 1 |

Each student's misconceptions are sampled from the lesson's catalog. Prior mastery gets Gaussian
noise. Teacher strategies are `socratic`, `direct` and `worked_example`.

## Setup

```bash
uv sync
```

**OpenRouter (default config).** Copy `.env.example` to `.env`, which is gitignored, and fill in
`OPENROUTER_API_KEY`. Or pass `--env-file path/to/file`.

**Local server.** `configs/local.yaml` points at an OpenAI-compatible server on `localhost:1235`.

## Usage

```bash
# offline dry run with built-in fake models (no API calls)
uv run teachsim run --offline --lesson lessons/pythagorean.yaml --out runs/demo.jsonl

# one episode on OpenRouter
uv run teachsim run --lesson lessons/pythagorean.yaml --strategy socratic \
  --students struggling,overconfident --max-turns 12 --llm-quiz --out runs/ep.jsonl

# grid: every strategy x every class mix
uv run teachsim sweep --lesson lessons/pythagorean.yaml \
  --mixes "struggling,overconfident;passive,curious_advanced;distracted,struggling,passive" \
  --episodes-per 3 --out runs/sweep.jsonl

# training data
uv run teachsim export --in runs/sweep.jsonl --format teacher_sft --out runs/teacher_sft.jsonl
uv run teachsim export --in runs/sweep.jsonl --format student_sft --out runs/student_sft.jsonl
```

**Cost.** An episode costs about one model call per turn. A malformed reply that needs a retry adds
one call, and `--llm-quiz` adds one call per student. Free OpenRouter models are limited to about
20 requests a minute, and the config spaces calls 3.5 s apart. When the upstream provider throttles
a free model (HTTP 429), the client retries and then falls through the role's `fallbacks`. If a run
still fails, the turns already generated are kept and the episode is marked `"complete": false`.
If only the optional `--llm-quiz` check fails, the episode stays complete and that student's
`llm_quiz` entry holds the error.

## Lesson format

See `lessons/pythagorean.yaml`. A lesson has these parts:

- **Objectives**, each with an id and a description.
- **A misconception catalog.** Each entry names the objective it blocks, the belief in the student's
  voice, and the correction a teacher must make.
- **A multiple-choice quiz.** Each item names its objective, and its `distractors` map each
  misconception to the wrong choice that a student holding it would pick.

## Episode record (`schema_version: 1`)

Each line of the output file is one episode, with these fields:

- **Identity:** `episode_id`, `seed`, `lesson`.
- **Teacher:** `teacher`, holding the strategy, model and whether the teacher sees the misconception
  catalog.
- **Students:** `student_model` and `students`, the full profiles.
- **States:** `initial_state` and `final_state`.
- **Quizzes:** `pre_quiz` and `post_quiz`, plus `llm_quiz` when requested.
- **Turns:** a list of turns (see below).
- **Status:** `complete` and `error`.
- **Summary:** `summary`, with per-student scores, mastery and misconceptions before and after, the
  number of LLM calls, and what ended the episode.

Each turn has these fields:

- **`speaker`, `role`, `name` and `text`.**
- **`labels`:** for the teacher, its move, targets, the misconception it targeted and who it
  addressed. For a student, the plan: intent, objective, whether the answer is correct, the
  misconception expressed, and whether the student attended.
- **`events`:** what happened to each student's state, such as learned, missed_turn,
  misconception_resolved or practice.
- **`state_after`:** every student's state after this turn.
- **`llm`:** the model that answered, the number of attempts, whether the reply parsed, latency and
  usage.

**The two export formats:**
- **`teacher_sft`:** the input is the lesson plus the transcript so far. Hidden student state is left
  out of the input, so a model trained on it learns from what a real teacher can observe. The state
  stays in the metadata for filtering or reward modelling.
- **`student_sft`:** the input is the student's archetype, hidden state and turn plan, for training
  better student simulators.

## Limitations

- **Rules are uncalibrated.** The constants in `state.py` are reasonable guesses, not fitted to real
  learners.
- **Teacher labels are self-reported.** The teacher model declares its own move, targets and the
  misconception it is addressing. An optional LLM judge to check those labels is not implemented.
- **Quizzes are short.** With five items, a single student's pre/post difference is noisy. Average
  over episodes.

## Tests

```bash
uv run pytest
```

The tests run offline with scripted models.
