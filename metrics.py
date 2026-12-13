from __future__ import annotations

import math
import json
import re
import string
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

NA = "N/A"
CITATION_RE = re.compile(r"\[([\w\-/]+)\]")
SENT_RE = re.compile(r"[.!?;\n]+")
PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})

VN_STOPWORDS = {
    "a", "anh", "ay", "ba", "bang", "bi", "boi", "cac", "cai", "can", "cho",
    "co", "con", "cua", "da", "dang", "de", "den", "di", "do", "duoc",
    "duoi", "gi", "giu", "hai", "hay", "hon", "khi", "khong", "la", "lai",
    "lam", "len", "mot", "nay", "neu", "nhu", "nhung", "noi", "o", "phai",
    "qua", "ra", "rang", "sau", "se", "su", "tai", "the", "thi", "theo",
    "thuoc", "tu", "tren", "trong", "va", "ve", "vi", "viec", "voi",
}
EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with",
}
STOPWORDS = VN_STOPWORDS | EN_STOPWORDS

ABSTENTION_MARKERS = (
    "khong du can cu",
    "khong du thong tin",
    "khong co cau tra loi",
    "khong tra loi duoc",
    "no answer",
    "i cannot answer",
    "insufficient information",
)


def normalize(text: str) -> str:
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower().translate(PUNCT_TABLE)
    return re.sub(r"\s+", " ", text).strip()


def content_tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[\w]+", normalize(text), re.UNICODE)
        if len(token) > 1 and token not in STOPWORDS and not token.isdigit()
    ]


def is_abstention(text: str) -> bool:
    norm = normalize(text)
    return (not norm) or any(marker in norm for marker in ABSTENTION_MARKERS)


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_toks = content_tokens(pred)
    gold_toks = content_tokens(gold)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_toks)
    recall = n_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def retrieval_metrics(retrieved: list[str] | None, gold: set[str]) -> dict[str, Any]:
    if retrieved is None:
        out: dict[str, Any] = {f"recall@{k}": NA for k in (1, 5, 10, 20)}
        out.update({f"precision@{k}": NA for k in (1, 5, 10, 20)})
        out["mrr"] = NA
        out["ndcg@10"] = NA
        return out
    out = {}
    for k in (1, 5, 10, 20):
        hits = len(set(retrieved[:k]) & gold)
        out[f"recall@{k}"] = hits / len(gold) if gold else 0.0
        out[f"precision@{k}"] = hits / k
    out["mrr"] = 0.0
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in gold:
            out["mrr"] = 1.0 / rank
            break
    out["ndcg@10"] = ndcg_at_k(retrieved, gold, 10)
    return out


def ndcg_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved[:k], start=1)
        if chunk_id in gold
    )
    ideal_hits = min(len(gold), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


def citation_metrics(pred_text: str, gold: set[str]) -> dict[str, Any]:
    cited = set(CITATION_RE.findall(pred_text or ""))
    if not cited and not gold:
        precision = recall = f1 = 1.0
    else:
        hits = len(cited & gold)
        precision = hits / len(cited) if cited else 0.0
        recall = hits / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "cited_chunk_ids_in_text": sorted(cited),
        "citation_p": precision,
        "citation_r": recall,
        "citation_f1": f1,
    }


def faithfulness(pred_text: str, evidence_texts: list[str]) -> dict[str, float]:
    sents = [sent for sent in SENT_RE.split(pred_text or "") if len(content_tokens(sent)) >= 3]
    if not sents:
        return {"evidence_consistency": 0.0, "hallucination_rate": 0.0}
    if not evidence_texts:
        return {"evidence_consistency": 0.0, "hallucination_rate": 1.0}
    evidence_vocab = set()
    for text in evidence_texts:
        evidence_vocab.update(content_tokens(text))
    supported = 0
    for sent in sents:
        toks = set(content_tokens(sent))
        if toks and len(toks & evidence_vocab) / len(toks) >= 0.6:
            supported += 1
    consistency = supported / len(sents)
    return {"evidence_consistency": consistency, "hallucination_rate": 1.0 - consistency}


def score_query(
    qa: dict[str, Any],
    prediction: str,
    evidence_texts: list[str],
    retrieved_chunk_ids: list[str] | None = None,
    judge_acc: float | None = None,
) -> dict[str, Any]:
    gold = set(map(str, qa.get("positive_chunk_ids") or []))
    gold_text = str(qa.get("answer") or "")
    pred_abstained = is_abstention(prediction)
    gold_abstained = bool(qa.get("is_unanswerable", False))
    em = exact_match(prediction, gold_text)
    f1 = token_f1(prediction, gold_text)
    if pred_abstained and gold_abstained:
        em = 1.0
        f1 = 1.0
    metrics: dict[str, Any] = {
        "em": em,
        "f1": f1,
        "judge_acc": NA if judge_acc is None else float(judge_acc),
        "pred_abstained": pred_abstained,
        "gold_abstained": gold_abstained,
        "abstention_accuracy": float(pred_abstained == gold_abstained),
    }
    metrics.update(retrieval_metrics(retrieved_chunk_ids, gold))
    metrics.update(citation_metrics(prediction, gold))
    metrics.update(faithfulness(prediction, evidence_texts))
    return metrics


def summarize(method: str, records: list[dict[str, Any]], config: dict[str, Any], build_stats: dict[str, Any]) -> dict[str, Any]:
    def mean(key: str) -> float | str:
        values = [float(row[key]) for row in records if row.get(key) not in (NA, None)]
        return sum(values) / len(values) if values else NA

    def total(key: str) -> float:
        return sum(float(row.get(key, 0.0) or 0.0) for row in records if row.get(key) != NA)

    build_stats_out = {
        "n_nodes": 0,
        "n_edges": 0,
        "bm25_build_time_s": 0.0,
        "dense_build_time_s": NA,
        "graph_build_time_s": NA,
        "embedding_input_tokens": NA,
        "embedding_cost_usd": NA,
        "graph_llm_cost_usd": NA,
    }
    build_stats_out.update(build_stats or {})

    return {
        "method": method,
        "n": len(records),
        "config": config,
        "em_mean": mean("em"),
        "f1_mean": mean("f1"),
        "judge_acc_mean": mean("judge_acc"),
        "recall_at_mean": {str(k): mean(f"recall@{k}") for k in (1, 5, 10, 20)},
        "precision_at_mean": {str(k): mean(f"precision@{k}") for k in (1, 5, 10, 20)},
        "ndcg_at_mean": {"10": mean("ndcg@10")},
        "mrr_mean": mean("mrr"),
        "citation_p_mean": mean("citation_p"),
        "citation_r_mean": mean("citation_r"),
        "citation_f1_mean": mean("citation_f1"),
        "evidence_consistency_mean": mean("evidence_consistency"),
        "hallucination_rate_mean": mean("hallucination_rate"),
        "abstention_accuracy": mean("abstention_accuracy"),
        "pred_abstention_rate": mean("pred_abstained"),
        "gold_abstention_rate": mean("gold_abstained"),
        "prompt_tokens_mean": mean("prompt_tokens"),
        "completion_tokens_mean": mean("completion_tokens"),
        "cost_usd_mean": mean("cost_usd"),
        "cost_usd_total": total("cost_usd"),
        "retrieval_latency_s_mean": mean("retrieval_latency_s"),
        "generation_latency_s_mean": mean("generation_latency_s"),
        "total_latency_s_mean": mean("total_latency_s"),
        "build_stats": build_stats_out,
        "by_complexity": stratify(records, "complexity_level"),
        "by_legal_category": stratify(records, "legal_category", top_n=10),
    }


def stratify(records: list[dict[str, Any]], key: str, top_n: int | None = None) -> dict[str, dict[str, Any]]:
    counts = Counter(str(row.get(key) or "Unknown") for row in records)
    labels = [label for label, _ in counts.most_common(top_n)] if top_n else sorted(counts)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        label = str(record.get(key) or "Unknown")
        if label in labels:
            groups[label].append(record)
    return {
        label: {
            "n": len(groups[label]),
            "f1": group_mean(groups[label], "f1"),
            "recall@10": group_mean(groups[label], "recall@10"),
            "citation_f1": group_mean(groups[label], "citation_f1"),
            "hallucination_rate": group_mean(groups[label], "hallucination_rate"),
            "abstention_accuracy": group_mean(groups[label], "abstention_accuracy"),
        }
        for label in labels
    }


def group_mean(rows: list[dict[str, Any]], key: str) -> float | str:
    values = [float(row[key]) for row in rows if row.get(key) not in (NA, None)]
    return sum(values) / len(values) if values else NA


def load_chunk_sidecar(path: str | Path) -> dict[str, dict[str, Any]]:
    sidecar_path = Path(path)
    out: dict[str, dict[str, Any]] = {}
    if not sidecar_path.exists():
        return out
    with sidecar_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            chunk_id = str(row.get("chunk_id") or "")
            if chunk_id:
                out[chunk_id] = row
    return out
