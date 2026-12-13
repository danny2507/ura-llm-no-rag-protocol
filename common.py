from __future__ import annotations

import json
import logging
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

LOGGER = logging.getLogger("llm_no_rag")

ABSTENTION_SENTINEL = "Khong du can cu phap ly de tra loi."


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def ensure_stdout_utf8() -> None:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def rewrite_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_env_if_present(env_path: Path | None) -> None:
    if env_path is None or load_dotenv is None:
        return
    if env_path.exists():
        load_dotenv(env_path, override=False)


def stable_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def corpus_signature(rows: list[dict[str, Any]]) -> str:
    payload = [
        {
            "chunk_id": str(row.get("chunk_id") or ""),
            "content": str(row.get("content") or row.get("article_text") or ""),
        }
        for row in rows
    ]
    return sha256_text(stable_json(payload))


def build_query(qa: dict[str, Any]) -> str:
    return f"{qa.get('situation') or ''}\n\n{qa.get('question') or ''}".strip()


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        qa_id = str(row.get("qa_id") or "")
        if qa_id:
            completed[qa_id] = row
    return completed


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, "", "N/A"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def llm_price_rates(model: str) -> tuple[float, float]:
    model_key = (model or "").lower()
    if "gpt-4o-mini" in model_key:
        default_input = 0.15
        default_output = 0.60
    elif model_key == "gpt-4o":
        default_input = 2.50
        default_output = 10.00
    elif model_key == "gpt-4.1-mini":
        default_input = 0.40
        default_output = 1.60
    elif model_key == "gpt-4.1":
        default_input = 2.00
        default_output = 8.00
    else:
        default_input = 0.0
        default_output = 0.0
    input_rate = float(os.getenv("OPENAI_INPUT_USD_PER_1M", str(default_input)) or default_input)
    output_rate = float(os.getenv("OPENAI_OUTPUT_USD_PER_1M", str(default_output)) or default_output)
    return input_rate, output_rate


def model_token_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_rate, output_rate = llm_price_rates(model)
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


def judge_price_rates(model: str) -> tuple[float, float]:
    input_default = 2.50 if (model or "").lower() == "gpt-4o" else 0.0
    output_default = 10.00 if (model or "").lower() == "gpt-4o" else 0.0
    input_rate = float(os.getenv("JUDGE_INPUT_USD_PER_1M", str(input_default)) or input_default)
    output_rate = float(os.getenv("JUDGE_OUTPUT_USD_PER_1M", str(output_default)) or output_default)
    return input_rate, output_rate


def judge_token_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_rate, output_rate = judge_price_rates(model)
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
