"""Reproducible supervised LoRA training for a grammar-constrained one-token answer."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from .learned import ACTIONS, DEFAULT_MODEL, LearnedPlanner

# Training families are written independently from the evaluation prompts.
TEMPLATES = {
    "join": (
        "Save a place for me on {slot}", "Make a booking for {slot}",
        "I'd like to reserve {slot}", "Register a reservation at {slot}",
        "Count me in for {slot}", "Get me onto the waiting list for {slot}",
        "Put my name down for {slot}", "I want to play on {slot}",
        "Please join the queue for {slot}", "Book {slot} and waitlist me if needed",
    ),
    "check": (
        "Is anyone using {slot}?", "Is {slot} open for play?",
        "Look up availability for {slot}", "Can you check if {slot} is free?",
        "Is {slot} taken yet?", "What's the status of {slot}?",
        "Show me the roster for {slot}", "Tell me if {slot} has room",
        "Any openings on {slot}?", "Who's got {slot}?",
    ),
    "cancel": (
        "I want to withdraw my place for {slot}", "Remove my name from {slot}",
        "I need to cancel my place on {slot}", "Give up my booking for {slot}",
        "I'd like to drop out of {slot}", "Let go of my reservation for {slot}",
        "Take me off the waitlist for {slot}", "Release the time I reserved at {slot}",
        "I can't make it to {slot}, cancel it", "Leave the queue for {slot}",
    ),
    "rules": (
        "Are waiting lists first come first served for {slot}?", "Explain the booking policy for {slot}",
        "What is the process for cancelling {slot}?", "What are the time limits for {slot}?",
        "Show me the rules for {slot}", "Does cancellation cost anything for {slot}?",
        "What is the refund policy on {slot}?", "How long may I play on {slot}?",
        "Which player gets promoted for {slot}?", "How many places are allowed on {slot}?",
    ),
    "clarify": (
        "Send directions to {slot}", "Order some snacks for {slot}",
        "Cancel and rebook {slot}", "Tell my friend about {slot}",
        "I was thinking about {slot}", "Move my booking for {slot} to next week",
        "Schedule a coach for {slot}", "Get some rackets for {slot}",
        "Change the lighting on {slot}", "Transfer {slot} to my teammate",
    ),
}


def examples(seed=42):
    rng = random.Random(seed)
    pool = [f"court {c} {day} at {hour}" for c in [1, 2, 3]
            for day in ["today", "tonight", "tomorrow", "2027-05-13", "2027-05-14"]
            for hour in ["4pm", "5pm", "6pm", "7pm", "8pm", "9pm", "16:00", "18:00", "20:00"]]
    rows = []
    for action in ACTIONS:
        for template in TEMPLATES[action]:
            for i, slot in enumerate(rng.sample(pool, 20)):
                # Some requests lack a day or a time. Do not teach the model to invent one.
                if i < 3:
                    slot = ("court one", "court two", "court three")[i]
                prefix = rng.choice(("", "Hi, ", "For badminton, ", ""))
                suffix = rng.choice(("", ".", ", please.")) if not template.endswith("?") else ""
                rows.append((prefix + template.format(slot=slot) + suffix, action))
    rng.shuffle(rows)
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("runs/adapter"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.threads, args.batch, args.epochs) < 1:
        parser.error("threads, batch and epochs must all be positive")
    import torch
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rows = examples(args.seed)
    planner = LearnedPlanner(args.model, adapter="", device=args.device)
    depth = planner.lm.config.num_hidden_layers
    config = LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"],
                        r=8, lora_alpha=16, layers_to_transform=list(range(max(0, depth - 8), depth)))
    planner.lm = get_peft_model(planner.lm, config)
    planner.lm.train()
    params = [p for p in planner.lm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01)
    start = time.perf_counter()
    curve = []
    for epoch in range(args.epochs):
        batch_rows = rows.copy()
        random.Random(args.seed + epoch).shuffle(batch_rows)
        for i in range(0, len(rows), args.batch):
            group = batch_rows[i:i + args.batch]
            targets = torch.tensor([ACTIONS.index(y) for _, y in group], device=args.device)
            opt.zero_grad(set_to_none=True)
            logits = planner.logits([x for x, _ in group])
            loss = torch.nn.functional.cross_entropy(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            curve.append(round(loss.item(), 5))
            if len(curve) % 10 == 1:
                print(f"step {len(curve)} loss={curve[-1]} time={time.perf_counter()-start:.1f}s", flush=True)
    run = {"training_samples": len(rows), "sha256": digest(rows), "seed": args.seed,
           "trainable_parameters": sum(p.numel() for p in params), "batch_size": args.batch,
           "epochs": args.epochs, "threads": args.threads, "device": args.device,
           "seconds": round(time.perf_counter()-start, 3), "cross_entropy": curve}
    args.output.mkdir(parents=True, exist_ok=True)
    planner.lm.save_pretrained(args.output, safe_serialization=True, save_embedding_layers=False)
    (args.output / "training.json").write_text(json.dumps(run, indent=2) + "\n")
    print(run)


if __name__ == "__main__":
    main()
