#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    from openai import AsyncOpenAI, OpenAI, BadRequestError
except ImportError:  # pragma: no cover
    AsyncOpenAI = None
    OpenAI = None
    BadRequestError = None

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402
    ABSTENTION_SENTINEL,
    append_jsonl,
    as_float,
    build_query,
    configure_logging,
    corpus_signature,
    ensure_stdout_utf8,
    load_completed,
    load_env_if_present,
    model_token_cost_usd,
    read_json,
    read_jsonl,
    write_json,
)
from judge_llm_no_rag import run_judge  # noqa: E402
from key_pool import ApiKeyPool, KeyPoolExhausted, load_pool_config, make_interactive_cycle_handler  # noqa: E402
from metrics import score_query, summarize  # noqa: E402

logger = logging.getLogger("run_eval_llm_no_rag")

SYSTEM_PROMPT = (
    "### Role\n"
    "You are a legal QA assistant.\n\n"
    "### Instruction\n"
    "Answer the legal question as carefully as possible.\n"
    "- Use the question and situation only.\n"
    f"- If you do not have enough legal basis, return exactly: \"{ABSTENTION_SENTINEL}\"\n"
    "- Do not invent citations.\n"
    "- Return the final result as a JSON object with exactly these keys: "
    "\"answer\" and \"explain\"."
)


def method_name(label: str) -> str:
    return label


def ensure_openai() -> None:
    if AsyncOpenAI is None or OpenAI is None:
        raise RuntimeError("The openai package is required. Run: uv pip install openai")


async def retry_with_backoff(fn, *, max_retries: int, sleep_s: float = 5.0):
    last_error: BaseException | None = None
    for attempt in range(max_retries):
        try:
            return await fn()
        except Exception as exc:  # pragma: no cover
            if BadRequestError is not None and isinstance(exc, BadRequestError):
                raise
            last_error = exc
            if attempt == max_retries - 1:
                break
            await asyncio.sleep(sleep_s)
    assert last_error is not None
    raise last_error


async def call_generation(
    client: Any,
    *,
    model: str,
    query_text: str,
    max_tokens: int,
) -> tuple[str, str, str, int, int]:
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query_text},
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    raw_text = response.choices[0].message.content or ""
    answer = raw_text.strip()
    explain = ""
    try:
        payload = json.loads(raw_text)
        answer = str(payload.get("answer") or "").strip() or answer
        explain = str(payload.get("explain") or "").strip()
    except json.JSONDecodeError:
        pass
    return answer, explain, raw_text, prompt_tokens, completion_tokens


def load_build_stats(out_dir: Path) -> dict[str, Any]:
    return read_json(out_dir / "build_stats.json", default={}) or {}


def write_summary(out_dir: Path, *, method: str, config: dict[str, Any]) -> dict[str, Any]:
    records = read_jsonl(out_dir / "per_query.jsonl")
    build_stats = load_build_stats(out_dir)
    summary = summarize(method_name(method), records, config, build_stats)
    write_json(out_dir / "summary.json", summary)
    return summary


def run_build_stage(
    *,
    corpus_rows: list[dict[str, Any]],
    out_dir: Path,
    method: str,
) -> dict[str, Any]:
    workspace_dir = out_dir / "workspace"
    instrumentation_dir = workspace_dir / "instrumentation"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    instrumentation_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    signature = corpus_signature(corpus_rows)
    build_stats = {
        "n_nodes": 0,
        "n_edges": 0,
        "bm25_build_time_s": 0.0,
        "dense_build_time_s": "N/A",
        "graph_build_time_s": "N/A",
        "embedding_input_tokens": "N/A",
        "embedding_cost_usd": "N/A",
        "graph_llm_cost_usd": 0.0,
        "corpus_signature": signature,
        "n_docs": len(corpus_rows),
        "retriever_method": "none",
        "build_elapsed_s": time.perf_counter() - started,
        "build_stage": "no_op",
    }
    write_json(out_dir / "build_stats.json", build_stats)
    write_json(
        workspace_dir / "build_state.json",
        {
            "stage": "build_complete",
            "method": method,
            "corpus_signature": signature,
            "n_docs": len(corpus_rows),
        },
    )
    append_jsonl(
        instrumentation_dir / "build_events.jsonl",
        {
            "event": "build_no_op",
            "method": method,
            "corpus_signature": signature,
            "n_docs": len(corpus_rows),
            "elapsed_s": build_stats["build_elapsed_s"],
            "ts": time.time(),
        },
    )
    return build_stats


async def main() -> None:
    parser = argparse.ArgumentParser(description="MiniRAG-style build/query harness for the LLM no-RAG baseline.")
    parser.add_argument("--env", type=Path, default=Path("../rag_baselines/.env"))
    parser.add_argument("--corpus", type=Path, default=Path("../data/law_corpus_qa_only.jsonl"))
    parser.add_argument("--eval", dest="eval_path", type=Path, default=Path("../data/evaluation/test.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--key-pool", type=Path, default=None)
    parser.add_argument("--budget-tokens", type=int, default=None)
    parser.add_argument("--on-cycle", choices=("ask", "restart", "stop"), default="ask")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--query-only", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--requery", action="store_true")
    parser.add_argument("--rejudge", action="store_true")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-retries", type=int, default=20)
    parser.add_argument("--retry-sleep-s", type=float, default=5.0)
    parser.add_argument("--method", default="LLM-no-RAG")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    ensure_stdout_utf8()
    configure_logging(args.verbose)
    load_env_if_present(args.env)
    ensure_openai()

    out_dir = args.out_dir.resolve()
    workspace_dir = out_dir / "workspace"
    instrumentation_dir = workspace_dir / "instrumentation"
    instrumentation_dir.mkdir(parents=True, exist_ok=True)

    if sum(bool(flag) for flag in (args.build_only, args.query_only, args.judge_only)) > 1:
        raise ValueError("Use at most one of --build-only, --query-only, or --judge-only.")

    corpus_rows = read_jsonl(args.corpus)
    eval_rows = read_jsonl(args.eval_path)
    if args.max_queries is not None:
        eval_rows = eval_rows[: max(0, int(args.max_queries))]
    if not eval_rows:
        raise RuntimeError(f"No eval rows found in {args.eval_path}")

    build_stats = load_build_stats(out_dir)
    if not args.query_only and not args.judge_only:
        build_stats = run_build_stage(corpus_rows=corpus_rows, out_dir=out_dir, method=args.method)

    config = {
        "method": args.method,
        "llm_model": args.llm_model,
        "judge_model": args.judge_model,
        "max_queries": args.max_queries,
        "max_tokens": args.max_tokens,
        "judge_enabled": not args.no_judge,
        "corpus": str(args.corpus),
        "eval": str(args.eval_path),
        "retrieval": "none",
        "abstention_sentinel": ABSTENTION_SENTINEL,
    }
    write_json(out_dir / "config.json", config)

    if args.build_only:
        write_summary(out_dir, method=args.method, config=config)
        print(json.dumps({"status": "build_only_complete", "build_stats": build_stats}, ensure_ascii=False, indent=2))
        return

    if args.judge_only:
        run_judge(
            run_dir=out_dir,
            env_path=args.env,
            judge_model=args.judge_model,
            base_url=args.base_url,
            key_pool_path=args.key_pool,
            budget_tokens=args.budget_tokens,
            on_cycle=args.on_cycle,
            rejudge=args.rejudge,
            method=args.method,
        )
        return

    key_pool: ApiKeyPool | None = None
    openai_client: Any = None
    if args.key_pool is not None:
        pool_config = load_pool_config(args.key_pool)
        cycle_auto = {"ask": None, "restart": "restart", "stop": "stop"}[args.on_cycle]
        key_pool = ApiKeyPool.from_config(
            pool_config,
            client_factory=lambda api_key: AsyncOpenAI(api_key=api_key, base_url=args.base_url),
            ledger_path=instrumentation_dir / "query_key_usage.json",
            budget_override=args.budget_tokens,
            count_embeddings_override=False,
            count_judge_override=False,
            on_cycle_complete=make_interactive_cycle_handler(auto=cycle_auto),
        )
    else:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY or OPENAI_KEY is required for query generation.")
        openai_client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)

    def get_async_client() -> Any:
        return key_pool.client if key_pool is not None else openai_client

    per_query_path = out_dir / "per_query.jsonl"
    raw_outputs_path = instrumentation_dir / "query_raw_outputs.jsonl"
    usage_path = instrumentation_dir / "query_llm_usage.jsonl"
    errors_path = out_dir / "query_errors.jsonl"
    if args.requery:
        for path in (per_query_path, raw_outputs_path, usage_path):
            if path.exists():
                path.unlink()
    completed = {} if args.requery else load_completed(per_query_path)

    processed = 0
    stop_reason: str | None = None
    for qa in eval_rows:
        qa_id = str(qa.get("qa_id") or "")
        if not qa_id:
            continue
        if qa_id in completed:
            continue

        query_text = build_query(qa)
        retrieval_latency_s = 0.0

        try:
            generation_started = time.perf_counter()
            used_key_name = key_pool.current_key_name if key_pool is not None else None
            answer, explain, raw_text, prompt_tokens, completion_tokens = await retry_with_backoff(
                lambda: call_generation(
                    get_async_client(),
                    model=args.llm_model,
                    query_text=query_text,
                    max_tokens=args.max_tokens,
                ),
                max_retries=args.max_retries,
                sleep_s=args.retry_sleep_s,
            )
            generation_latency_s = time.perf_counter() - generation_started
            if key_pool is not None:
                key_pool.add_llm_usage(prompt_tokens, completion_tokens)
        except KeyPoolExhausted as exc:
            stop_reason = str(exc)
            append_jsonl(
                errors_path,
                {
                    "qa_id": qa_id,
                    "error_type": "KeyPoolExhausted",
                    "error": str(exc),
                    "ts": time.time(),
                },
            )
            break
        except Exception as exc:  # pragma: no cover
            append_jsonl(
                errors_path,
                {
                    "qa_id": qa_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "ts": time.time(),
                },
            )
            continue

        append_jsonl(
            usage_path,
            {
                "qa_id": qa_id,
                "model": args.llm_model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed_s": generation_latency_s,
                "key_name": used_key_name,
            },
        )
        append_jsonl(
            raw_outputs_path,
            {
                "qa_id": qa_id,
                "raw_response": raw_text,
                "answer": answer,
                "explain": explain,
            },
        )

        record = {
            "qa_id": qa_id,
            "method": method_name(args.method),
            "question": qa.get("question"),
            "full_query": query_text,
            "gold_answer": qa.get("answer"),
            "gold_chunk_ids": list(map(str, qa.get("positive_chunk_ids") or [])),
            "prediction": answer,
            "retrieved_chunk_ids": None,
            "evidence_texts": [],
            "complexity_level": qa.get("complexity_level"),
            "legal_category": qa.get("legal_category"),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "generation_prompt_tokens": prompt_tokens,
            "generation_completion_tokens": completion_tokens,
            "judge_prompt_tokens": 0,
            "judge_completion_tokens": 0,
            "cost_usd": model_token_cost_usd(args.llm_model, prompt_tokens, completion_tokens),
            "retrieval_latency_s": retrieval_latency_s,
            "generation_latency_s": generation_latency_s,
            "total_latency_s": retrieval_latency_s + generation_latency_s,
            "gold_abstained": bool(qa.get("is_unanswerable", False)),
        }
        record.update(score_query(qa, answer, [], None, judge_acc=None))
        append_jsonl(per_query_path, record)
        processed += 1

    if key_pool is not None:
        config["key_pool"] = key_pool.usage_summary()
        write_json(out_dir / "config.json", config)

    final_completed = load_completed(per_query_path)
    summary = write_summary(out_dir, method=args.method, config=config)
    print(
        json.dumps(
            {
                "processed_new_queries": processed,
                "total_records": len(final_completed),
                "remaining_queries": sum(
                    1
                    for qa in eval_rows
                    if str(qa.get("qa_id") or "") and str(qa.get("qa_id")) not in final_completed
                ),
                "f1_mean": summary.get("f1_mean"),
                "stopped_early": stop_reason,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.no_judge:
        return

    run_judge(
        run_dir=out_dir,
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
    asyncio.run(main())
