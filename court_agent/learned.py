"""One-token intent routing. The language model can never supply a user, key or raw SQL."""
import os

from .planner import Plan, extract_slots

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
ACTIONS = ("join", "check", "cancel", "rules", "clarify")
TOKENS = (" book", " check", " cancel", " rules", " ask")


def prompt(text: str) -> str:
    return ("Choose book, check availability, cancel, rules or ask if unclear.\n"
            f"Request: {text}\nAction:")


def assemble(action: str, text: str) -> Plan:
    slots = {} if action in {"clarify", "rules"} else extract_slots(text)
    return Plan(action=action, **slots)


class LearnedPlanner:
    """Use the next-token logits over five legal continuations. Exact slots stay literal."""

    def __init__(self, model: str | None = None, adapter: str | None = None, device: str = "cpu"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        model = model or os.environ.get("COURT_MODEL", DEFAULT_MODEL)
        if adapter is None:
            adapter = os.environ.get("COURT_ADAPTER")
        revision = REVISION if model == DEFAULT_MODEL else None
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        ids = [self.tok.encode(t, add_special_tokens=False) for t in TOKENS]
        if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(TOKENS):
            raise ValueError("This model needs five distinct single-token action labels")
        self.ids = [i[0] for i in ids]
        self.lm = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, torch_dtype=torch.float32, use_safetensors=True
        ).to(device).eval()
        if adapter:
            self.load_adapter(adapter)
            if os.getenv("COURT_INT8") == "1":
                self.quantize()

    def load_adapter(self, path):
        from peft import PeftModel
        self.lm = PeftModel.from_pretrained(self.lm, path).merge_and_unload().eval()

    def quantize(self) -> int:
        import torch
        if self.device != "cpu":
            raise ValueError("Dynamic INT8 requires CPU inference")
        torch.ao.quantization.quantize_dynamic(
            self.lm, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
        return sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
                   for m in self.lm.modules())

    def logits(self, texts: list[str]):
        tokens = self.tok([prompt(x) for x in texts], return_tensors="pt",
                          padding=True, add_special_tokens=False).to(self.device)
        mask = tokens.attention_mask
        positions = (mask.cumsum(1) - 1).clamp(min=0)
        logits = self.lm(**tokens, position_ids=positions, logits_to_keep=1, use_cache=False).logits
        return logits[:, -1, self.ids].float()

    def batch(self, texts: list[str]) -> list[Plan]:
        import torch
        with torch.inference_mode():
            predicted = self.logits(texts).argmax(1).tolist()
        return [assemble(ACTIONS[i], text) for text, i in zip(texts, predicted)]

    def plan(self, text: str) -> Plan:
        return self.batch([text])[0]
