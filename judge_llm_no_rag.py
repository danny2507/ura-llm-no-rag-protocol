from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

from common import (
    configure_logging,
    ensure_stdout_utf8,
    judge_token_cost_usd,
    load_env_if_present,
    read_json,
    read_jsonl,
    rewrite_jsonl,
    write_json,
)
from key_pool import ApiKeyPool, KeyPoolExhausted, load_pool_config, make_interactive_cycle_handler
from metrics import score_query, summarize

LOGGER = logging.getLogger("judge_llm_no_rag")

SYSTEM_PROMPT_STD = """### Role
You are an expert language model evaluator. Your task is to evaluate the model prediction given a ground truth.

### Instruction
- If the prediction is "no answer" -> False
- If the prediction contains the ground truth verbatim -> True
- If the prediction paraphrases the ground truth -> True
- If the prediction contradicts the ground truth -> False
- Evaluation is language-agnostic: ignore whether the prediction is in English or Vietnamese

### Note
- The prediction may contain extra explanatory text: ignore it
- Output ONLY the single token `True` or `False`. No explanation."""

USER_TEMPLATE = """Question: {question}
Ground truth: {gold_answer}
Prediction: {prediction}"""


def reconstruct_qa(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": record.get("gold_answer"),
        "positive_chunk_ids": record.get("gold_chunk_ids") or [],
        "is_unanswerable": bool(record.get("gold_abstained", False)),
    }


def has_judge_acc(record: dict[str, Any]) -> bool:
    value = record.get("judge_acc")
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_judge_verdict(text: str) -> float:
    normalized = text.strip().lower()
    if re.search(r"\btrue\b", normalized):
        return 1.0
    if re.search(r"\bfalse\b", normalized):
        return 0.0
    raise ValueError(f"Could not parse judge verdict from: {text!r}")


def call_openai_judge(client: OpenAI, model: str, prompt: str) -> tuple[str, int, int]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_STD},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=32,
    )
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    text = (response.choices[0].message.content or "").strip()
    return text, prompt_tokens, completion_tokens


def run_judge(
    *,
    run_dir: Path,
    env_path: Path | None,
    judge_model: str,
    base_url: str | None,
    key_pool_path: Path | None,
    budget_tokens: int | None,
    on_cycle: str,
    rejudge: bool,
    method: str,
) -> None:
    if OpenAI is None:
        raise RuntimeError("The openai package is required. Run: uv pip install openai")
    load_env_if_present(env_path)
    per_query_path = run_dir / "per_query.jsonl"
    if not per_query_path.exists():
        raise FileNotFoundError(f"per_query.jsonl not found: {per_query_path}")
    records = read_jsonl(per_query_path)
    if not records:
        LOGGER.warning("No per-query records found in %s", per_query_path)
        return

    key_pool: ApiKeyPool | None = None
    if key_pool_path is not None:
        pool_config = load_pool_config(key_pool_path)
        cycle_auto = {"ask": None, "restart": "restart", "stop": "stop"}[on_cycle]
        key_pool = ApiKeyPool.from_config(
            pool_config,
            client_factory=lambda api_key: OpenAI(api_key=api_key, base_url=base_url),
            ledger_path=run_dir / "workspace" / "instrumentation" / "judge_key_usage.json",
            budget_override=budget_tokens,
            count_embeddings_override=False,
            count_judge_override=True,
            on_cycle_complete=make_interactive_cycle_handler(auto=cycle_auto),
        )
        get_client = lambda: key_pool.client
    else:
        import os

        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY or OPENAI_KEY is required for judge generation.")
        client = OpenAI(api_key=api_key, base_url=base_url)
        get_client = lambda: client

    judged = 0
    for record in records:
        if not rejudge and has_judge_acc(record):
            continue
        prompt = USER_TEMPLATE.format(
            question=record.get("full_query") or record.get("question") or "",
            gold_answer=record.get("gold_answer") or "",
            prediction=record.get("prediction") or "",
        )
        try:
            text, prompt_tokens, completion_tokens = call_openai_judge(get_client(), judge_model, prompt)
        except KeyPoolExhausted:
            LOGGER.warning("Judge stopped because all keys reached budget.")
            break
        verdict = parse_judge_verdict(text)
        judge_cost_usd = judge_token_cost_usd(judge_model, prompt_tokens, completion_tokens)
        record["judge_prompt_tokens"] = prompt_tokens
        record["judge_completion_tokens"] = completion_tokens
        record["judge_cost_usd"] = judge_cost_usd
        record["judge_acc"] = verdict
        refreshed_metrics = score_query(
            reconstruct_qa(record),
            str(record.get("prediction") or ""),
            list(record.get("evidence_texts") or []),
            record.get("retrieved_chunk_ids"),
            judge_acc=verdict,
        )
        record.update(refreshed_metrics)
        judged += 1
        if key_pool is not None:
            try:
                key_pool.add_judge_usage(prompt_tokens, completion_tokens)
            except KeyPoolExhausted:
                rewrite_jsonl(per_query_path, records)
                LOGGER.warning("Judge stopped because all keys reached budget.")
                break
        rewrite_jsonl(per_query_path, records)

    build_stats = read_json(run_dir / "build_stats.json", default={}) or {}
    summary = summarize(method, records, read_json(run_dir / "config.json", default={}) or {}, build_stats)
    write_json(run_dir / "summary.json", summary)
    LOGGER.info("Judged %s record(s) in %s", judged, per_query_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge an existing LLM no-RAG eval run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=Path("../rag_baselines/.env"))
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--key-pool", type=Path, default=None)
    parser.add_argument("--budget-tokens", type=int, default=None)
    parser.add_argument("--on-cycle", choices=("ask", "restart", "stop"), default="ask")
    parser.add_argument("--rejudge", action="store_true")
    parser.add_argument("--method", default="LLM-no-RAG")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    ensure_stdout_utf8()
    configure_logging(args.verbose)
    run_judge(
        run_dir=args.run_dir,
        env_path=args.env,
        judge_model=args.judge_model,
        base_url=args.base_url,
        key_pool_path=args.key_pool,
        budget_tokens=args.budget_tokens,
        on_cycle=args.on_cycle,
        rejudge=args.rejudge,
        method=args.method,
    )


if __name__ == "__main__":
    main()
