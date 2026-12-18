# Can a small language model route booking requests?

A reservation is a state change. A good-looking reply is insufficient evidence that the right player joined the right queue. This experiment compares four planners against the same transactional service and verifies the final roster for each request.

## Measured CPU results

| Planner | Tasks passed | Wrong writes rejected | Batch 1 p95 | Batch 1 req/s | Batch 8 req/s |
|---|---:|---:|---:|---:|---:|
| Rules | 114/120 | 0 | — | — | — |
| Base LM | 83/120 | 21 | 169.06 ms | 9.20 | 15.26 |
| Merged LoRA | 90/120 | 8 | 149.38 ms | 9.73 | 14.51 |
| LoRA + dynamic INT8 | 49/120 | 12 | 63.09 ms | 20.33 | 39.92 |

Keep the rules planner as the default. LoRA improved the base model by 7 tasks and cut rejected write proposals from 21 to 8. Routine tasks rose from 15/30 to 29/30, but contention cases fell from 24/30 to 14/30. The adapter frequently mistook a cancellation for an ambiguous request. Dynamic INT8 roughly doubled serial throughput while losing 41 successes relative to merged LoRA. Worse, 53 of its 120 decisions changed when batched, versus zero for both floating-point runs. That makes this quantization setting unsuitable for deciding which action to propose.

The 120 tasks come from 20 scripted scenarios with six variants each. They are correlated synthetic examples, so the counts say little about a new venue, language or real traffic. A test fixture approves only an exact proposed write. A wrongly proposed action can therefore leave the database untouched while still failing the task. The read-only, missing-argument and ambiguous requests can also pass without a write. See the [raw measurements](results/learning.json), [fixtures](court_agent/benchmark.py) and [SQL replay](court_agent/evaluate.py).

## What the model learns

The [planner](court_agent/learned.py) uses [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). It scores five allowed next tokens for each English message. These map to creating a booking or waitlist entry, reading availability, cancelling, retrieving policy and requesting clarification. The same literal parser extracts the day, court and hour for every local planner. Identity, consent and idempotency keys remain outside the model.

The [training job](court_agent/sft.py) creates 1,000 synthetic requests across five balanced intents from 50 hand-written stems. It uses one epoch of supervised next-token loss restricted to the five legal choices. LoRA adapts the query and value projections in the final eight layers with rank 8 and alpha 16. This trains 122,880 parameters. AdamW uses a learning rate of 0.002, minibatches of 16 and seed 42. No complete training request appears in the test set. The vocabulary and task domain intentionally overlap.

The [comparison script](court_agent/compare.py) verifies the generation digest and rejects repeated test messages or exact train/test collisions. It evaluates the base model, merges the LoRA adapter and finally applies dynamic INT8 to linear layers. All three use the same prompt and decoding constraint.

## Reproduce

Run these commands from the repository root in a fresh Python 3.12 environment on Linux x86-64. The default run needs no API key or GPU. Model weights are downloaded from the pinned public Hugging Face snapshot.

```sh
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements-ml.txt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m court_agent.sft
python -m court_agent.compare
COURT_PLANNER=learned COURT_ADAPTER=runs/adapter python -m court_agent.app evaluate --out runs/tasks.json
COURT_PLANNER=learned COURT_ADAPTER=runs/adapter COURT_INT8=1 python -m court_agent.app serve
```

Training saves a local adapter and a loss trace under `runs/adapter/`. The comparison writes `runs/learning.json`. The repository contains the measured JSON and code to recreate the adapter. Use `--skip-int8` if the platform lacks dynamic quantization support. To try a larger model, pass the same `--model` to both scripts and set `COURT_MODEL` for serving. Retrain the adapter for every new base model. The code checks that each response is a distinct single token.

## Measurement scope

The measured run used Python 3.12, PyTorch 2.6.0 CPU, four intra-op threads and a shared AMD EPYC 9V74 host. The timer covers tokenization, forward pass, constrained selection and literal slot parsing. It excludes loading, warmup, network calls, SQL and user confirmation. One warmup batch precedes each condition. The serial p95 is the nearest-rank percentile of 120 individual requests. Batch-eight throughput uses 15 full batches with no queuing delay. Reported task scores always use serial predictions. The raw log records how many decisions change with batching. Timings depend on CPU load and hardware. No GPU, vLLM or multi-node results are implied.
