"""Compare language planning and round-trip SQL replay on the exact same scenarios."""
import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from .benchmark import cases
from .evaluate import evaluate
from .learned import DEFAULT_MODEL, REVISION, LearnedPlanner
from .planner import RulesPlanner
from .sft import digest, examples


def model_name(model):
    """Recognize a locally cached copy of the default safetensors without leaking its path."""
    path = Path(model) / "model.safetensors"
    if not Path(model).is_dir():
        return model
    if path.is_file():
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if sha == "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c":
            return DEFAULT_MODEL
    return Path(model).name


def time_batches(planner, texts, size):
    planner.batch(texts[:size])  # Untimed warmup. No model loads or database work in this timer.
    times, plans = [], {}
    for index in range(0, len(texts), size):
        group = texts[index:index+size]
        start = time.perf_counter()
        answers = planner.batch(group)
        times.append(time.perf_counter() - start)
        plans.update(zip(group, answers, strict=True))
    return plans, {
        "batch_size": size,
        "batches": len(times),
        "p95_batch_ms": round(1000 * sorted(times)[math.ceil(0.95 * len(times))-1], 2),
        "requests_per_second": round(len(texts) / sum(times), 2),
    }


def summary(planner):
    report = evaluate(planner)
    mistakes = Counter(
        f"{t['expected']['action']} -> {t['predicted']['action'] if t['predicted'] else 'invalid'}"
        for t in report["tasks"] if not t["action_ok"]
    )
    return {**report["summary"], "confusions": dict(sorted(mistakes.items()))}


def score(planner, texts):
    timings = []
    for size in (1, 8):
        plans, timing = time_batches(planner, texts, size)
        if size == 1:
            serial = plans
        timing["changes_vs_batch_one"] = sum(plans[t] != serial[t] for t in texts)
        timings.append(timing)

    class Predicted:
        def plan(self, text):
            return serial[text]

    # Only predictions are cached. The evaluator still checks every database side effect.
    return {**summary(Predicted()), "timings": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SmolLM2 ID or a local snapshot")
    parser.add_argument("--adapter", type=Path, default=Path("runs/adapter"))
    parser.add_argument("--output", type=Path, default=Path("runs/learning.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-int8", action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    training = json.loads((args.adapter / "training.json").read_text())
    rows = examples(training["seed"])
    texts = [c.text for c in cases()]
    if digest(rows) != training["sha256"]:
        raise ValueError("Regenerate the adapter with this version of the training generator.")
    if len(texts) != len(set(texts)) or set(texts).intersection(t for t, _ in rows):
        raise ValueError("Duplicate or contaminated evaluation prompt")

    planner = LearnedPlanner(args.model, adapter="")
    result = {
        "model": model_name(args.model),
        "torch": str(torch.__version__), "device": "cpu", "threads": args.threads,
        "training": training, "test_prompts_sha256": digest(texts), "rules": summary(RulesPlanner()),
    }
    if result["model"] == DEFAULT_MODEL:
        result["revision"] = REVISION

    def measure(key):
        result[key] = score(planner, texts)
        print(key, result[key], flush=True)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    measure("prompt")
    planner.load_adapter(args.adapter)
    measure("lora")
    if not args.skip_int8:
        result["quantized_linear_layers"] = planner.quantize()
        measure("lora_int8")


if __name__ == "__main__":
    main()
