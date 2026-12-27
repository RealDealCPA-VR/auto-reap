"""Near-duplicate and leakage filtering (PRD FR-1.3).

Two-phase filter over the EVAL set (calibration is never modified):

1. WITHIN-EVAL  -- drop any eval item whose prompt is a near-duplicate of an
   earlier kept eval item (first occurrence wins; ordering is the stable id order).
2. LEAKAGE      -- drop any surviving eval item too similar to ANY calibration
   item (held-out guarantee: zero overlap with calibration).

Backends:

- ``fuzzy``     -- rapidfuzz ``token_set_ratio / 100 >= threshold``. No extra deps,
  fast enough for 2000 x 500 comparisons.
- ``embedding`` -- ``provider.embed`` + cosine ``>= threshold`` (PRD's cosine >= 0.90
  filter). Works offline through MockProvider.embed; online through any
  OpenAI-compatible ``/v1/embeddings`` endpoint (e.g. LM Studio).

Comparisons run on ``comparable_text`` (embedded synthetic long documents are
stripped first) so long-context items are judged on their task text, not on
shared filler paragraphs. For records that carry a ``json_schema``, the schema's
canonical JSON is also stripped from the prompt before comparison: every item of
a json_schema domain legitimately repeats the same schema block, and that shared
boilerplate must not read as similarity.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from reaplab.core.hashing import canonical_json
from reaplab.core.providers import LLMProvider
from reaplab.core.records import CalibrationRecord, EvalRecord
from reaplab.datagen.synthdoc import comparable_text

Backend = Literal["fuzzy", "embedding"]

REASON_WITHIN_EVAL = "near_dup_within_eval"
REASON_LEAKS_CALIBRATION = "leaks_calibration"


class DroppedItem(BaseModel):
    """One eval record removed by the filter, with its closest match."""

    id: str
    reason: Literal["near_dup_within_eval", "leaks_calibration"]
    similar_to: str  # id of the kept eval / calibration record it collided with
    similarity: float


class DedupReport(BaseModel):
    """Audit trail for one filter run; serialized to dedup_report_v1.json."""

    backend: str
    threshold: float
    eval_in: int
    eval_kept: int
    calibration_count: int
    dropped: list[DroppedItem] = Field(default_factory=list)


def _record_text(
    record: CalibrationRecord | EvalRecord,
    domain_schema_json: dict[str, str] | None = None,
) -> str:
    """Comparison text for one record: prompt minus its own known boilerplate
    (embedded long documents; the domain's repeated schema block), normalized."""
    prompt = record.prompt
    schema = getattr(record, "json_schema", None)
    if schema:
        prompt = prompt.replace(canonical_json(schema), " ")
    elif domain_schema_json and record.domain in domain_schema_json:
        # CalibrationRecord carries no json_schema field, so strip the domain's
        # schema block by domain name for an apples-to-apples leakage check.
        prompt = prompt.replace(domain_schema_json[record.domain], " ")
    return comparable_text(prompt)


def _normalize_vec(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else [0.0] * len(v)


def _embed_all(provider: LLMProvider, texts: list[str], chunk: int = 128) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), chunk):
        batch = texts[i : i + chunk]
        part = provider.embed(batch)
        if part is None:
            raise ValueError(
                "dedup_backend='embedding' needs an embedding-capable provider, but "
                f"{provider.name!r} cannot embed. Set data.embedding_provider to an "
                "openai-compat endpoint with an embedding model loaded (e.g. LM Studio at "
                "http://localhost:1234/v1), or switch data.dedup_backend to 'fuzzy'."
            )
        if len(part) != len(batch):
            raise ValueError(
                f"embedding provider {provider.name!r} returned {len(part)} vectors for "
                f"{len(batch)} inputs; cannot align embeddings safely."
            )
        out.extend(part)
    return out


def _build_similarity(
    eval_texts: list[str],
    cal_texts: list[str],
    *,
    backend: Backend,
    threshold: float,
    provider: LLMProvider | None,
) -> Callable[[int, int, bool], float]:
    if backend == "embedding":
        if provider is None:
            raise ValueError(
                "dedup_backend='embedding' requires a provider. Set data.embedding_provider "
                "in your sweep YAML (an openai-compat endpoint with an embedding model), or "
                "switch data.dedup_backend to 'fuzzy'."
            )
        eval_vecs = [_normalize_vec(v) for v in _embed_all(provider, eval_texts)]
        cal_vecs = [_normalize_vec(v) for v in _embed_all(provider, cal_texts)]
        dims = {len(v) for v in (*eval_vecs, *cal_vecs)}
        if len(dims) > 1:
            raise ValueError(
                f"embedding provider {provider.name!r} returned inconsistent vector dimensions: "
                f"{sorted(dims)}"
            )

        def _emb_sim(i: int, j: int, against_cal: bool) -> float:
            other = cal_vecs[j] if against_cal else eval_vecs[j]
            dot = sum(map(operator.mul, eval_vecs[i], other))
            # Pre-normalization can round identical unit vectors to 1.0 +/- 1e-16;
            # snap near-1.0 so threshold=1.0 catches exact duplicates reliably.
            return 1.0 if abs(dot - 1.0) <= 1e-12 else dot

        return _emb_sim

    cutoff = threshold * 100.0

    def _fuzzy_sim(i: int, j: int, against_cal: bool) -> float:
        other = cal_texts[j] if against_cal else eval_texts[j]
        return fuzz.token_set_ratio(eval_texts[i], other, score_cutoff=cutoff) / 100.0

    return _fuzzy_sim


def _first_collision(
    i: int,
    candidates: range | list[int],
    similarity: Callable[[int, int, bool], float],
    threshold: float,
    *,
    against_cal: bool,
) -> tuple[int, float] | None:
    for j in candidates:
        sim = similarity(i, j, against_cal)
        if sim >= threshold:
            return j, sim
    return None


def filter_near_duplicates(
    eval_records: list[EvalRecord],
    calibration_records: list[CalibrationRecord],
    *,
    threshold: float = 0.90,
    backend: Backend = "fuzzy",
    provider: LLMProvider | None = None,
) -> tuple[list[EvalRecord], DedupReport]:
    """Filter the eval set: intra-eval near-dups first, then leakage vs. calibration.

    Returns (kept eval records in original order, report). Raises ValueError with
    a fix-it message when backend == "embedding" but no embedding-capable provider
    was supplied.
    """
    if backend not in ("fuzzy", "embedding"):
        raise ValueError(f"unknown dedup backend {backend!r}; use 'fuzzy' or 'embedding'")
    if not 0 < threshold <= 1:
        raise ValueError(f"near_dup_threshold must be in (0, 1], got {threshold}")

    domain_schema_json: dict[str, str] = {}
    for r in eval_records:
        if r.json_schema and r.domain not in domain_schema_json:
            domain_schema_json[r.domain] = canonical_json(r.json_schema)

    eval_texts = [_record_text(r, domain_schema_json) for r in eval_records]
    cal_texts = [_record_text(r, domain_schema_json) for r in calibration_records]
    similarity = _build_similarity(
        eval_texts, cal_texts, backend=backend, threshold=threshold, provider=provider
    )

    dropped: list[DroppedItem] = []

    # Phase 1: within-eval, first occurrence wins.
    kept_idx: list[int] = []
    for i in range(len(eval_records)):
        hit = _first_collision(i, kept_idx, similarity, threshold, against_cal=False)
        if hit is None:
            kept_idx.append(i)
        else:
            dropped.append(
                DroppedItem(
                    id=eval_records[i].id,
                    reason=REASON_WITHIN_EVAL,
                    similar_to=eval_records[hit[0]].id,
                    similarity=round(hit[1], 4),
                )
            )

    # Phase 2: leakage against ANY calibration item.
    final_idx: list[int] = []
    cal_range = range(len(calibration_records))
    for i in kept_idx:
        leak = _first_collision(i, cal_range, similarity, threshold, against_cal=True)
        if leak is None:
            final_idx.append(i)
        else:
            dropped.append(
                DroppedItem(
                    id=eval_records[i].id,
                    reason=REASON_LEAKS_CALIBRATION,
                    similar_to=calibration_records[leak[0]].id,
                    similarity=round(leak[1], 4),
                )
            )

    kept = [eval_records[i] for i in final_idx]
    report = DedupReport(
        backend=backend,
        threshold=threshold,
        eval_in=len(eval_records),
        eval_kept=len(kept),
        calibration_count=len(calibration_records),
        dropped=dropped,
    )
    return kept, report
