<p align="center"><picture><source media="(max-width: 767px)" srcset="docs/assets/banner-phone.svg"><img src="docs/assets/banner.svg" width="100%" alt="Verdict: Asks the expensive model last. Python, llama.cpp, Qwen3 4B, Docker."></picture></p>

Verdict answers a list of tasks while spending as few paid tokens as possible. It tries plain code first, then a small model running on the same machine, and checks each answer. It asks a large paid model only when that check fails.

I built it in July 2026 for the AMD Developer Hackathon (ACT II, Track 1). Only tokens sent to the paid Fireworks models counted, while local work was free. The grading machine had 2 CPU cores and 4 GB of memory, with 10 minutes for the whole run.

[How it works](#how-it-works) · [How answers are checked](#how-answers-are-checked) · [Measured](#measured) · [Run it](#run-it) · [Tests](#tests) · [Limits](#limits)

## Highlights

- **Three levels of cost.** Plain Python, then a local 4B model, then the paid API. A task moves up only when the cheaper level could not answer it.
- **Code checks the model.** Calculations are run, code is executed, extracted data is matched against a schema, and summaries are counted.
- **One repair before paying.** When a check fails, the local model sees the exact error and usually gets another try.
- **Every task gets an answer.** Results are written after each task, and a slow task falls back to one short remote call.
- **Small.** Three Python dependencies. The app starts and stops its own `llama-server`.

## How it works

```mermaid
flowchart TB
    T[Task] --> D{"Exact match for<br/>a plain-code handler?"}
    D -->|yes| R[(results.json)]
    D -->|no| C["Local model names<br/>one of 8 categories"]
    C --> S["Local model answers"]
    S --> V{"Check passes?"}
    V -->|yes| R
    V -->|no, repair left| S
    V -->|no| P["One call to<br/>the paid model"]
    P --> R
```

1. **Plain code.** Strict handlers answer arithmetic, percentages, dates, unit conversion, letter counts and similar questions without any model. They must match the whole question, because a handler that fires on a word problem it only resembles would be confidently wrong.
2. **Classify.** The local model reads the task and names its category in one word. An earlier version used keywords and kept misrouting: "answer in one sentence" went to summaries, and "is Python better than Java" went to sentiment.
3. **Answer and check.** Each category has its own solver and its own check, listed below.
4. **Escalate.** The paid model gets the task with greetings and spare whitespace removed, one short instruction and a tight token limit. Its identity is chosen before the run, so nothing is spent on exploring.

## How answers are checked

| Category | What the local model does | What decides |
|---|---|---|
| Math | Writes a small Python program | The program runs and prints a short answer |
| Code generation | Writes the function | It parses. Tests built from the task's examples raise the confidence |
| Debugging | Returns the corrected code | It runs, and matches the expected output if the task gives one |
| Named entities | Returns JSON | It fits a schema with four allowed types |
| Summary | Writes the summary | Sentences, words or bullets are counted against the request |
| Sentiment | Gives a label and a reason | The label is valid and confidence is high enough |
| Logic | Ends with a `FINAL:` line | Confidence is high enough |
| Factual | Answers in a few sentences | Confidence is high enough |

**The model never does the arithmetic.** It only translates the question into Python, and a separate process runs the program with a 5-second CPU limit, 1 GB of memory and a 4-second timeout.

**Confidence** is used where nothing can be run or counted. It comes from the average log-probability of the answer's tokens, turned into a probability with Platt scaling. An answer below the threshold for its category goes to the paid model.

### Staying inside the time limit

| Guard | What it does |
|---|---|
| Time budget | Compares the time left with the measured cost per task. Under pressure it skips repairs and extra checks |
| Task limit | After 25 seconds, the task gets one remote answer of at most 100 tokens |
| Remote failure | The best local answer is kept, even if it was not verified |
| Crash | One failed task does not stop the others, and `results.json` stays valid JSON |

### Decisions

| Choice | Instead of | Reason |
|---|---|---|
| Check the answer | Ask the model if it is sure | Running code gives evidence. A small model's opinion of itself does not |
| Local model classifies | Keywords | Keywords broke on paraphrases, and local tokens are free |
| One sample per task | Two or three that vote | On 2 cores the second sample did not finish in time |
| Remote model fixed in advance | Trying several during the run | Every exploratory call would count against the score |

## Measured

On the 2-core CPU setup, using the 29 tasks in `hard_tasks.json`:

| Setting | Escalated | Median time per task |
|---|---|---|
| Two generations at once | 22 of 29 | |
| One at a time | 14 of 29 | 10 s, about half |

Running two at once split the cores and pushed every task to its 25-second limit. The local model produced about 8 to 9 tokens a second, and the token limits per category are sized to that speed.

These numbers come from development runs and are recorded as comments in [`settings.py`](src/core/settings.py) and [`categories.yaml`](config/categories.yaml). They count escalations, not correctness: this repository does not include an accuracy score.

## Run it

### Without a model

Needs Python 3.12 or newer on Linux or macOS. Mock models stand in for both real ones, so this shows the pipeline, not real answers.

```sh
git clone https://github.com/ankitkr-04/verdict.git
cd verdict
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python eval/golden.py
```

Answers land in `outputs/golden/results.json`. Next to it are one line per task with its route, tokens and timings, and a summary of the run.

### With Docker

The image builds `llama-server` and includes the model weights, so expect a download of a few gigabytes.

```sh
docker buildx build --platform linux/amd64 -t verdict --load .
mkdir -p input output && cp eval/mock_tasks/tasks.sample.json input/tasks.json

docker run --rm --cpus=2 \
  -v "$PWD/input:/input" -v "$PWD/output:/output" \
  -e FIREWORKS_API_KEY -e FIREWORKS_BASE_URL -e ALLOWED_MODELS \
  verdict
```

| Input | Output |
|---|---|
| `[{"task_id": "t1", "prompt": "What is 15% of 240?"}]` | `[{"task_id": "t1", "answer": "36"}]` |

### Settings

| Variable | Purpose |
|---|---|
| `FIREWORKS_API_KEY`, `FIREWORKS_BASE_URL` | Access to the paid API |
| `ALLOWED_MODELS` | Comma-separated remote models. No other model is ever called |
| `VERDICT_LOCAL_MODEL_PROFILE` | Local model: `qwen3-4b-2507` (default), `phi4-mini`, `qwen25-3b`, `qwen35-4b` |
| `VERDICT_LOCAL_BACKEND`, `VERDICT_REMOTE_BACKEND` | Set to `mock` to run without models |
| `VERDICT_TASK_CONCURRENCY` | Tasks in progress at once |

Prompts, limits and thresholds for each category are in [`categories.yaml`](config/categories.yaml). More settings are in [`.env.example`](.env.example) and [`settings.py`](src/core/settings.py).

### Chat page

A Streamlit page sends one question through the same pipeline and shows the route it took. It uses the backends set in the environment.

```sh
pip install -r requirements-frontend.txt
VERDICT_LOCAL_BACKEND=mock VERDICT_REMOTE_BACKEND=mock streamlit run src/frontend/app.py
```

## Tests

| Command | Checks |
|---|---|
| `python eval/test_deterministic.py` | 36 questions the plain-code handlers must answer, and 16 they must leave to a model |
| `python eval/golden.py` | A full run on 20 tasks: valid JSON, no empty answers, complete metrics |
| `VERDICT_MOCK_FAIL_RATE=0.5 python eval/golden.py` | The same run with half of the mock answers damaged |
| `python eval/golden.py --real-local` | The same run with the real local model |

Two more tools prepare a real run: `eval/bakeoff.py` compares the allowed remote models, and `eval/calibrate.py` fits the confidence curve from labelled answers.

## Project layout

```
main.py            reads tasks, runs the pipeline, writes results
config/            prompts, limits, model choice, confidence curve
src/
├── pipeline/      run loop, results writer, ledger, metrics
├── routing/       classifier, time budget, calibration, prompt trimming
├── solvers/       plain-code handlers and one solver per category
├── verification/  execution, schema, counting and agreement checks
├── llm/           local server, local and remote clients, mocks
└── frontend/      Streamlit chat page
eval/              sample tasks, tests, bake-off, calibration
```

## Limits

- **Confidence is not proof.** A fluent wrong answer can pass in the sentiment, logic and factual categories.
- **A check is only as strong as what it measures.** A summary of the right length can still miss the point, and a program that runs can still solve the wrong problem.
- **The confidence curve was set from a small set of correct answers**, not fitted on a large labelled set.
- **Model-written code is limited, not sandboxed.** It has CPU, memory and time limits, but it can still reach files and the network. Run untrusted tasks only inside the container.
- **Two concurrency defaults disagree.** The server handles one generation at a time, while two tasks may start together, so the second waits. Set `VERDICT_TASK_CONCURRENCY=1` on a small CPU.
- **The last budget level, `panic`, behaves like the one before it.** Nothing treats it differently yet.
