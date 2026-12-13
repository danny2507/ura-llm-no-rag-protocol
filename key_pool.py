from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEFAULT_BUDGET_TOKENS = 2_000_000


class KeyPoolExhausted(RuntimeError):
    """Raised when every key in the pool has reached its token budget."""


def _mask(api_key: str) -> str:
    if not api_key:
        return "<empty>"
    if len(api_key) <= 8:
        return "****"
    return f"{api_key[:4]}...{api_key[-4:]}"


def make_interactive_cycle_handler(
    *,
    auto: str | None = None,
) -> Callable[["ApiKeyPool"], bool]:
    def handler(pool: "ApiKeyPool") -> bool:
        if auto == "restart":
            logger.warning("Full cycle complete; auto-restart enabled -> resetting budgets.")
            return True
        if auto == "stop":
            logger.warning("Full cycle complete; auto-stop enabled -> stopping.")
            return False

        import sys

        if not sys.stdin or not sys.stdin.isatty():
            logger.warning(
                "Full cycle complete and stdin is not interactive; stopping. "
                "Re-run with --on-cycle restart to continue automatically."
            )
            return False

        prompt = (
            f"\n[ApiKeyPool] All {len(pool.usage_summary()['keys'])} key(s) have each spent their "
            f"{pool.budget_tokens:,}-token budget.\n"
            "Restart from scratch (reset all per-key budgets to zero and continue)? [y/N]: "
        )
        try:
            answer = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in ("y", "yes")

    return handler


@dataclass
class KeyUsage:
    name: str
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    embedding_tokens: int = 0
    judge_prompt_tokens: int = 0
    judge_completion_tokens: int = 0

    def budget_total(self, *, count_embeddings: bool, count_judge: bool) -> int:
        total = self.llm_prompt_tokens + self.llm_completion_tokens
        if count_embeddings:
            total += self.embedding_tokens
        if count_judge:
            total += self.judge_prompt_tokens + self.judge_completion_tokens
        return total

    def grand_total(self) -> int:
        return (
            self.llm_prompt_tokens
            + self.llm_completion_tokens
            + self.embedding_tokens
            + self.judge_prompt_tokens
            + self.judge_completion_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "llm_prompt_tokens": self.llm_prompt_tokens,
            "llm_completion_tokens": self.llm_completion_tokens,
            "embedding_tokens": self.embedding_tokens,
            "judge_prompt_tokens": self.judge_prompt_tokens,
            "judge_completion_tokens": self.judge_completion_tokens,
            "grand_total": self.grand_total(),
        }


@dataclass
class _KeyEntry:
    name: str
    api_key: str
    usage: KeyUsage = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = KeyUsage(name=self.name)


def load_pool_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Key pool file not found: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Key pool file must be a JSON object: {config_path}")
    return data


def _normalize_keys(raw_keys: Any) -> list[tuple[str, str]]:
    if not isinstance(raw_keys, list) or not raw_keys:
        raise ValueError("Key pool file must define a non-empty 'keys' list.")
    normalized: list[tuple[str, str]] = []
    for idx, entry in enumerate(raw_keys, start=1):
        if isinstance(entry, str):
            name, api_key = f"key_{idx}", entry
        elif isinstance(entry, dict):
            api_key = str(entry.get("api_key") or entry.get("key") or "").strip()
            name = str(entry.get("name") or f"key_{idx}")
        else:
            raise ValueError(f"Unsupported key entry at index {idx}: {type(entry)!r}")
        if not api_key:
            raise ValueError(f"Key entry '{name}' has an empty api_key.")
        normalized.append((name, api_key))
    names = [name for name, _ in normalized]
    if len(set(names)) != len(names):
        raise ValueError("Key pool 'keys' contains duplicate names; names must be unique.")
    return normalized


class ApiKeyPool:
    def __init__(
        self,
        *,
        keys: list[tuple[str, str]],
        client_factory: Callable[[str], Any],
        budget_tokens: int = DEFAULT_BUDGET_TOKENS,
        count_embeddings: bool = True,
        count_judge: bool = True,
        ledger_path: str | Path | None = None,
        on_cycle_complete: Callable[["ApiKeyPool"], bool] | None = None,
    ) -> None:
        if budget_tokens <= 0:
            raise ValueError("budget_tokens must be positive.")
        self._entries = [_KeyEntry(name=name, api_key=api_key) for name, api_key in keys]
        self._client_factory = client_factory
        self.budget_tokens = int(budget_tokens)
        self.count_embeddings = bool(count_embeddings)
        self.count_judge = bool(count_judge)
        self._ledger_path = Path(ledger_path) if ledger_path else None
        self._on_cycle_complete = on_cycle_complete
        self._index = 0
        self._cycle_start_name: str | None = None
        self._cycles_completed = 0
        self._load_ledger()
        if self._cycle_start_name is None or all(entry.name != self._cycle_start_name for entry in self._entries):
            self._cycle_start_name = self._entries[0].name
        self._index = self._first_available_index_or_cycle()
        self.client = self._client_factory(self._entries[self._index].api_key)
        logger.info(
            f"ApiKeyPool active key '{self.current_key_name}' "
            f"({_mask(self._entries[self._index].api_key)}); "
            f"budget={self.budget_tokens:,} tokens/key; {len(self._entries)} key(s); "
            f"cycle_start='{self._cycle_start_name}'; cycles_completed={self._cycles_completed}."
        )

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        client_factory: Callable[[str], Any],
        ledger_path: str | Path | None = None,
        budget_override: int | None = None,
        count_embeddings_override: bool | None = None,
        count_judge_override: bool | None = None,
        on_cycle_complete: Callable[["ApiKeyPool"], bool] | None = None,
    ) -> "ApiKeyPool":
        keys = _normalize_keys(config.get("keys"))
        budget = budget_override if budget_override is not None else int(
            config.get("budget_tokens", DEFAULT_BUDGET_TOKENS) or DEFAULT_BUDGET_TOKENS
        )
        count_embeddings = (
            count_embeddings_override
            if count_embeddings_override is not None
            else bool(config.get("count_embeddings", True))
        )
        count_judge = (
            count_judge_override
            if count_judge_override is not None
            else bool(config.get("count_judge", True))
        )
        return cls(
            keys=keys,
            client_factory=client_factory,
            budget_tokens=budget,
            count_embeddings=count_embeddings,
            count_judge=count_judge,
            ledger_path=ledger_path,
            on_cycle_complete=on_cycle_complete,
        )

    @property
    def current_key_name(self) -> str:
        return self._entries[self._index].name

    @property
    def current_api_key(self) -> str:
        return self._entries[self._index].api_key

    def _current_usage(self) -> KeyUsage:
        return self._entries[self._index].usage

    def _is_over_budget(self, usage: KeyUsage) -> bool:
        return usage.budget_total(
            count_embeddings=self.count_embeddings,
            count_judge=self.count_judge,
        ) >= self.budget_tokens

    def _first_available_index_or_cycle(self) -> int:
        start = self._name_to_index(self._cycle_start_name)
        for offset in range(len(self._entries)):
            idx = (start + offset) % len(self._entries)
            if not self._is_over_budget(self._entries[idx].usage):
                return idx
        raise KeyPoolExhausted(
            "All keys in the pool have already reached the token budget "
            f"({self.budget_tokens:,} tokens/key). Reset the usage ledger, "
            "add more keys, or raise the budget."
        )

    def _name_to_index(self, name: str | None) -> int:
        for idx, entry in enumerate(self._entries):
            if entry.name == name:
                return idx
        return 0

    def add_llm_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        usage = self._current_usage()
        usage.llm_prompt_tokens += max(0, int(prompt_tokens))
        usage.llm_completion_tokens += max(0, int(completion_tokens))
        self._after_usage()

    def add_embedding_usage(self, tokens: int) -> None:
        usage = self._current_usage()
        usage.embedding_tokens += max(0, int(tokens))
        self._after_usage()

    def add_judge_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        usage = self._current_usage()
        usage.judge_prompt_tokens += max(0, int(prompt_tokens))
        usage.judge_completion_tokens += max(0, int(completion_tokens))
        self._after_usage()

    def _after_usage(self) -> None:
        self._persist_ledger()
        if self._is_over_budget(self._current_usage()):
            self._rotate()

    def reset_usage(self, *, new_start: str | None = None) -> None:
        for entry in self._entries:
            entry.usage = KeyUsage(name=entry.name)
        if new_start is not None and any(entry.name == new_start for entry in self._entries):
            self._cycle_start_name = new_start
        self._persist_ledger()
        logger.warning(f"ApiKeyPool usage reset; cycle anchored at key '{self._cycle_start_name}'.")

    def _rotate(self) -> None:
        spent = self._current_usage().budget_total(
            count_embeddings=self.count_embeddings,
            count_judge=self.count_judge,
        )
        exhausted_name = self.current_key_name
        for offset in range(1, len(self._entries) + 1):
            candidate = (self._index + offset) % len(self._entries)
            if not self._is_over_budget(self._entries[candidate].usage):
                self._index = candidate
                self.client = self._client_factory(self._entries[candidate].api_key)
                logger.warning(
                    f"ApiKeyPool rotated: key '{exhausted_name}' hit budget "
                    f"({spent:,} >= {self.budget_tokens:,}). "
                    f"Switching to key '{self.current_key_name}' "
                    f"({_mask(self._entries[candidate].api_key)})."
                )
                self._persist_ledger()
                return

        self._cycles_completed += 1
        self._persist_ledger()
        logger.warning(
            f"ApiKeyPool full cycle complete: all {len(self._entries)} key(s) hit budget "
            f"(cycle started at '{self._cycle_start_name}')."
        )
        if self._on_cycle_complete is not None and self._on_cycle_complete(self):
            self.reset_usage()
            self._index = self._name_to_index(self._cycle_start_name)
            self.client = self._client_factory(self._entries[self._index].api_key)
            logger.warning(f"ApiKeyPool restarting from scratch at key '{self.current_key_name}'.")
            return
        raise KeyPoolExhausted(
            f"Full cycle complete: every key reached its budget "
            f"({self.budget_tokens:,} tokens/key, {len(self._entries)} key(s))."
        )

    def usage_summary(self) -> dict[str, Any]:
        return {
            "budget_tokens": self.budget_tokens,
            "count_embeddings": self.count_embeddings,
            "count_judge": self.count_judge,
            "active_key": self.current_key_name,
            "cycle_start": self._cycle_start_name,
            "cycles_completed": self._cycles_completed,
            "keys": [entry.usage.to_dict() for entry in self._entries],
        }

    def _load_ledger(self) -> None:
        if not self._ledger_path or not self._ledger_path.exists():
            return
        try:
            data = json.loads(self._ledger_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(f"ApiKeyPool could not read ledger {self._ledger_path}: {exc}")
            return
        by_name = {row.get("name"): row for row in data.get("keys", []) if isinstance(row, dict)}
        for entry in self._entries:
            row = by_name.get(entry.name)
            if not row:
                continue
            entry.usage = KeyUsage(
                name=entry.name,
                llm_prompt_tokens=int(row.get("llm_prompt_tokens", 0) or 0),
                llm_completion_tokens=int(row.get("llm_completion_tokens", 0) or 0),
                embedding_tokens=int(row.get("embedding_tokens", 0) or 0),
                judge_prompt_tokens=int(row.get("judge_prompt_tokens", 0) or 0),
                judge_completion_tokens=int(row.get("judge_completion_tokens", 0) or 0),
            )
        persisted_start = data.get("cycle_start")
        if isinstance(persisted_start, str) and any(entry.name == persisted_start for entry in self._entries):
            self._cycle_start_name = persisted_start
        self._cycles_completed = int(data.get("cycles_completed", 0) or 0)

    def _persist_ledger(self) -> None:
        if not self._ledger_path:
            return
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger_path.write_text(
            json.dumps(self.usage_summary(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
