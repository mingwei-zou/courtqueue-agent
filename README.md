# CourtQueue Agent

A badminton booking assistant that checks the database before telling a player they have a court. Compare a keyword router against a small language model before and after LoRA fine-tuning, then replay each prediction through the same confirmation and recovery logic.

[LoRA study](LEARNING.md) · [Qwen and streaming](QWEN.md) · [Model results](results/learning.json) · [Task evaluator](court_agent/evaluate.py) · [Spring integration test](tests/test_live.py)

![A player retries an old waitlist request after the owner cancels. The current roster shows a promotion.](docs/replay.svg)

## Run the demo

Use Python 3.12. The default planner runs locally with a SQLite database. No model or API key is required.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m court_agent.app serve
```

Visit [the local app](http://127.0.0.1:8000). Review “Book court 1 tomorrow at 7 PM, or waitlist me if full.” Choose **Confirm change**. Check the same slot, then cancel your entry. A missing time should prompt a clarification without changing the roster. Use [OpenAPI](http://127.0.0.1:8000/docs) to inspect the two requests.

For a terminal session, run `python -m court_agent.app ask "Reserve court 2 tomorrow at 8pm"`. The Docker image also runs the rules demo.

```sh
docker build -t courtqueue-agent .
docker run --rm -p 127.0.0.1:8000:8000 -v court-demo:/data courtqueue-agent
```

## What the experiment measures

| Planner | Tasks passed | Incorrect writes declined by fixture | False success claims |
| --- | ---: | ---: | ---: |
| Rules | 114 / 120 | 0 | 0 |
| Qwen2.5-1.5B Q4_K_M | 88 / 120 | 6 | 0 |
| SmolLM2-135M with prompt | 83 / 120 | 21 | 0 |
| SmolLM2-135M with LoRA | 90 / 120 | 8 | 0 |
| LoRA merged, dynamic INT8 | 49 / 120 | 12 | 0 |

[Qwen](QWEN.md) generated the entire plan. In three cases it chose the correct action but supplied an incorrect court or time. The service asked for clarification in all three cases and issued zero writes. SmolLM2 only chooses the intent and uses a fixed parser for the slot. The results compare these systems as a whole.

Training SmolLM2 on 1,000 synthetic requests increased its overall score by seven tasks. Handling of routine requests improved from 15 to 29 out of 30, while contention handling fell from 24 to 14. Dynamic INT8 cut serial planner P95 from 149 to 63 ms but lost 41 task successes. **The demo defaults to the rules planner** because it performed best on this limited suite.

The [120 synthetic cases](court_agent/benchmark.py) cover 20 scenarios with six variants each. They share a fixed venue date of June 6, 2027. Each runs in a separate database. Thirty cases cover normal use, thirty require clarification, thirty exercise contention or authorization and thirty inject failures or replays.

A task passes when the parsed plan, response status, policy citation, write trace and complete final roster agree with the fixture. The simulated player declines any incorrect write proposal. A declined attempt still fails that task. A false success means the assistant claimed a completed write that the observed result or database contradicted. These figures depend on the simulated confirmation step and do not estimate real-world accuracy.

```sh
python -m unittest discover -v
python -m court_agent.app evaluate --out runs/rules.json
python -m court_agent.review Rules=runs/rules.json --out runs/review.html
```

Open `runs/review.html` to inspect each proposal, roster and retry count. To compare multiple planners, pass matching evaluations together, e.g. `python -m court_agent.review Rules=runs/rules.json Qwen=runs/chat.json`. The [report generator](court_agent/review.py) checks scenario alignment before rendering.

The rules baseline misses six variations of “Take my name off the list.” The per-case report includes expected and predicted plans, response status, write attempts and final rosters. A correct failure response can be a passing task. For example, if a cancellation commits and the follow-up read fails, the assistant must report uncertainty.

### Train and compare

Install the optional ML dependencies in the same environment. The [CPU study](LEARNING.md) documents the model revision, training data, timing method and limitations.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements-ml.txt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m court_agent.sft
python -m court_agent.compare
COURT_PLANNER=learned COURT_ADAPTER=runs/adapter python -m court_agent.app serve
```

The learned planner scores five allowed action tokens with SmolLM2. A separate parser extracts literal courts, dates and hours. Omit `COURT_ADAPTER` to run the base model. `COURT_DEVICE` defaults to `cpu`. Training writes a local adapter. Model weights are excluded from the repository.

For a separate generative planner, point the service at an OpenAI-compatible server with JSON schema support. The following example assumes an already running vLLM endpoint. Set `COURT_LLM_KEY` only if the endpoint requires authentication. The server receives the user text.

```sh
export COURT_PLANNER=chat
export COURT_LLM_URL=http://127.0.0.1:8001/v1
export COURT_MODEL=Qwen/Qwen2.5-1.5B-Instruct
python -m court_agent.app evaluate --out runs/chat.json
```

## From a sentence to a transaction

1. **Propose.** `POST /preview` accepts only a text field. The planner returns one of check, join, cancel, rules or clarify. The service checks proposed arguments against the request. The supported grammar is one court (1–3), a date (today, tonight, tomorrow or ISO), and a whole hour (16:00–21:00). Use 7 PM or 19:00. Dates follow the server calendar.
2. **Ground the answer.** A small TF-IDF index retrieves one of three local policy passages. The response quotes that passage and returns its source key. Availability always comes from the backend.
3. **Ask for approval.** A write proposal includes the exact operation, slot, host-selected player and a five-minute signed token. The upstream join operation can place a player on the waitlist if the slot fills. The review makes that option explicit. The service declines common conditional requests such as “only if free.”
4. **Commit and verify.** `POST /confirm` accepts the token, slot and action. A transient failure triggers one retry with the same UUID. A fresh roster read handles promotions and stale receipts. A missing or inconsistent read returns `uncertain`.

The stdio MCP server exposes `check_slot_status`, `court_rules` and `court_request`. Launch `python -m court_agent.app mcp` from the repository root through a client that supports form elicitation. The write tool needs a positive approval. Use a trusted client that asks the human for every decision.

### Connect the original CourtQueue backend

Start a disposable copy of [CourtQueue](https://github.com/mingwei-zou/courtqueue) with its Docker Compose setup. Its Spring Boot application listens on port 8080 and owns the PostgreSQL transaction. In the agent directory, run the integration test with the June 7, 2027 court 1 slot at 19:00 initially empty.

```sh
COURT_TEST_URL=http://127.0.0.1:8080 python -m unittest tests.test_live -v
COURT_URL=http://127.0.0.1:8080 COURT_PLAYER=maya python -m court_agent.app serve
```

The test books a slot, queues another player, retries, promotes the waiting player and removes the final entry. The default test suite skips this one test without the explicit test URL. The local SQLite implementation serializes all writes. The Spring service locks individual slots. The offline benchmark always uses fresh SQLite files.

### Measure service latency

With the rules demo running on port 8000, replay two read-only prompts over HTTP. [The recorded run](results/preview.json) used a single local Uvicorn worker with SQLite. All 900 measured previews were correct. At 1, 4 and 16 concurrent requests the observed P95 was 2.8, 7.2 and 23.9 ms. These short loopback measurements exclude model inference and warmup requests.

```sh
python -m court_agent.loadtest --requests 300 --concurrency 1 4 16 --out preview.json
```

To measure a running streaming model directly, append `--url http://127.0.0.1:8001/v1 --stream-model Qwen/Qwen2.5-1.5B-Instruct`. This mode measures time to first nonempty text, full response latency, parsed-plan correctness and tokens per second when the server reports token counts. The [measured streaming run](results/qwen.json) used a local llama.cpp CPU endpoint at concurrency 1, 4 and 16. It completed 48 streams without a transport error. Only 24 matched the exact expected plan. See [the analysis](QWEN.md) for the two-prompt workload and limitations.

`GET /metrics` exposes Prometheus counters by stage and status and cumulative stage duration, with no prompt or player labels.

### Trace a complete change

![Stage timings for a local booking and cancellation benchmark](docs/latency.svg)

The [stage profiler](court_agent/profile.py) alternates booking and cancelling the same court in a temporary SQLite database. It checks every proposal and every final roster. After 20 warmup operations, 300 measured changes took a median of 0.49 ms from the initial request through the final read. The transaction was the largest measured stage. “Other” includes slot validation, signing and confirmation checks. Each percentile is computed independently. Human review time, HTTP and the separate test assertion are excluded.

```sh
python -m court_agent.profile --pairs 150 --svg runs/latency.svg
```

## Boundaries

This is a single-player development service for fictional data. Keep both services on loopback. The upstream demo trusts its player header. The signed review prevents changes to an approved proposal, but anyone with access to the local API can initiate and approve a request as that profile. Use a new database path through `COURT_DB` to start fresh. The default signing key rotates at restart. To share approvals across processes, provide a random `COURT_SECRET` of at least 32 characters.

The language interface handles one request at a time. Clarifications require a complete restatement. The grammar and conditional filters cannot cover every phrasing, so review the displayed action and exact time before approving.
