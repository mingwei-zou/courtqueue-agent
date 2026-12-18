# Full-plan generation with Qwen2.5

Can a single prompt recover all four fields and drive the booking service? This run used the existing [ChatPlanner](court_agent/planner.py) with Qwen2.5-1.5B-Instruct, quantized as Q4_K_M and served locally by llama.cpp. The model generated the action, day, court and hour under a JSON schema. The agent independently checked literal slot arguments before permitting a change. No adapter or external API was involved.

## Task outcomes

Qwen produced the right action for **91/120** requests, the exact four-field plan for **88/120** and the correct task outcome for **88/120**. The final roster matched in 108 cases. The evaluator counted 6 rejected write proposals and 0 false success claims.

Each group contained 30 cases. Qwen passed 24 routine tasks, 16 clarification tasks, 24 contention tasks and 24 recovery tasks. Field errors overlapped across requests, with 29 action, 0 day, 4 court and 6 hour mismatches.

The most common confusion was reading availability instead of joining (11 cases). Three requests had the right action but wrong arguments. The model rounded a 16:30 booking down to 16:00 and filled in court 2 for two availability questions that omitted the court. All three led to clarification without any attempted write. The JSON schema restricted the shape of the answer, while comparing its values with the original request caught these errors.

These are 120 synthetic messages covering 20 scenarios. A task checks the proposed plan, response status, policy citation, write attempts and SQLite roster. A simulated user declines incorrect writes. A correct roster can therefore coexist with an incorrect plan. The [small-model study](LEARNING.md) uses a different task boundary. SmolLM2 selects one action, and code supplies the slot fields. Comparing the two approaches does not isolate model size.

## Streaming experiment

| Concurrent requests | Exact plans | HTTP or stream errors | First text p95 | Response p95 | Tokens/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 8/16 | 0 | 151.563 ms | 932.674 ms | 40.38 |
| 4 | 8/16 | 0 | 126.236 ms | 1797.319 ms | 74.77 |
| 16 | 8/16 | 0 | 5099.966 ms | 6512.829 ms | 74.8 |

Four concurrent clients raised throughput from 40.38 to 74.77 tokens/s. Sixteen clients provided almost no further throughput, and the slowest request took 6.51 seconds. All 48 responses streamed successfully, but only 24 matched the expected plan. The streaming client alternated two repeated questions, one slot check and one waitlist policy request. Each level had 16 measured calls after warmup. The endpoint had four slots. Time to first text includes queuing. Throughput counts completion tokens over the full measured interval. All percentiles use nearest rank, so each p95 is the sample maximum. This short test measures a warm model on loopback with repeated prefixes. It excludes UI, approval and database latency.

## Reproduce

Use Python 3.12 with the main repository requirements installed, plus the [llama.cpp b13435 CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13435). The recorded run used a shared x86-64 AMD EPYC 9V74 host. The following commands assume Linux, a local `llama-server` executable on PATH, and the repository root as the current directory. The model download is about 1.1 GB.

```sh
mkdir -p runs
model=qwen2.5-1.5b-instruct-q4_k_m.gguf
revision=91cad51170dc346986eccefdc2dd33a9da36ead9
curl -fL "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/$revision/$model" -o "runs/$model"
echo "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  runs/$model" | sha256sum -c -
llama-server -m "runs/$model" -a qwen25 --host 127.0.0.1 --port 18472 \
  -ngl 0 -t 6 -tb 6 -np 4 -c 4096 --cache-ram 128 --seed 42
```

In another shell, leave the same server running for all three commands.

```sh
export COURT_MODEL=qwen25 COURT_PLANNER=chat COURT_LLM_URL=http://127.0.0.1:18472/v1
python -c 'from court_agent.app import planner_from_env; print(planner_from_env().plan("Check court 1 tomorrow at 7 pm."))'
python -m court_agent.app evaluate --out runs/qwen-tasks.json
python -m court_agent.loadtest --url "$COURT_LLM_URL" --stream-model qwen25 \
  --requests 16 --concurrency 1 4 16 --out runs/qwen-stream.json
```

The [recorded result](results/qwen.json) combines the task summary, a count of mismatches for each field and the streaming measurements. The local task report also retains each generated plan and the associated roster check.
