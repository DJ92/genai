"""Spending cap, enforced before each request from the worst case it could cost."""
import fcntl
import json
import threading
from pathlib import Path

HARD_CAP = 60.0  # USD, over all phases. Raising it is a code change on purpose.
# USD per million tokens: input, 5-minute cache write, cache read, output.
# https://platform.claude.com/docs/en/about-claude/pricing, read on 2026-12-26.
PRICES = {
    "claude-haiku-4-5-20251001": (1.00, 1.25, 0.10, 5.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),  # prompts up to 100,000 tokens
    "claude-sonnet-5-6": (2.00, 2.50, 0.10, 10.00),
    "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00),
}
LONG_PROMPT = 100_000  # Haiku 5.5 costs five times as much above this


class BudgetExceeded(Exception):
    pass


def cost(model: str, usage: dict) -> float:
    n = [usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                     "cache_read_input_tokens", "output_tokens")]
    factor = 5 if model == "claude-haiku-5-5" and sum(n[:3]) > LONG_PROMPT else 1
    return factor * sum(t * p for t, p in zip(n, PRICES[model])) / 1e6


def worst_case(model: str, prompt_bytes: int, max_tokens: int) -> float:
    """A token is at least one byte, so the prompt cannot have more tokens than bytes."""
    return cost(model, {"cache_creation_input_tokens": prompt_bytes, "output_tokens": max_tokens})


class Budget:
    """Append-only ledger. Spend survives restarts, and one process at a time may hold it."""

    def __init__(self, ledger: Path, cap: float):
        if not 0 < cap <= HARD_CAP:
            raise ValueError(f"cap must be above 0 and at most {HARD_CAP}")
        self.cap, self.reserved = cap, 0.0
        self._lock = threading.Lock()
        ledger.parent.mkdir(parents=True, exist_ok=True)
        self._file = ledger.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._file.close()
            raise RuntimeError(f"{ledger} is in use by another run") from None
        self._file.seek(0)
        self.spent = sum(json.loads(line)["usd"] for line in self._file)

    def reserve(self, usd: float) -> None:
        with self._lock:
            if self.spent + self.reserved + usd > self.cap:
                raise BudgetExceeded(f"spent {self.spent:.2f} of {self.cap:.2f} USD")
            self.reserved += usd

    def settle(self, reserved: float, usd: float, **note) -> None:
        with self._lock:
            self.reserved -= reserved
            self.spent += usd
            if usd:
                self._file.write(json.dumps({"usd": round(usd, 8), **note}) + "\n")
                self._file.flush()

    def close(self) -> None:
        self._file.close()
