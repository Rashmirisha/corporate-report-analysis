"""Stage 2 agent runner — enforces company isolation.

This module is the SINGLE place that builds an evidence pack for a company
and hands it to the LLM. Any code path that wants to run an agent must go
through `analyze_company(...)` here. That way "Agent A never sees Company
B" is enforced by construction, not by convention.

Public API:
    analyze_company(company, *, client=None, force_stub=False)
        → AgentAnalysis

    run_analysis_for(state_a, state_b, *, client=None) -> dict[Company, AgentAnalysis]
        → runs both agents with the same shared LLM client

    get_state(company) -> AgentRunState
        → latest run status + result for one company

    reset_state(company) -> None
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, Dict, List, Optional

from app.agents.llm_client import LLMClient, make_default_client
from app.agents.prompts import (
    coerce_llm_json,
    compact_agent_schema,
    default_queries,
    fill_company_metadata,
    system_prompt,
    user_prompt,
)
from app.agents.schemas import AgentAnalysis, AgentRunState, EvidenceRef
from app.retrieval.retriever import RetrievalHit, Retriever, build_retrievers
from app import runtime_state
from app.schemas import Company, CompanyState


# Evidence budget per agent run. A local 3B model on a 2-core CPU cannot
# process a 10k-token prompt plus a long JSON reply inside a reasonable
# timeout, so keep the pack focused: each of the 9 section-biased queries
# contributes at most this many chunks/tables (deduped across queries).
EVIDENCE_TOP_K_CHUNKS = max(1, int(os.environ.get("CRA_EVIDENCE_TOP_K_CHUNKS", "2")))
EVIDENCE_TOP_K_TABLES = max(0, int(os.environ.get("CRA_EVIDENCE_TOP_K_TABLES", "1")))


# ---------- isolation guard ----------

class IsolationViolation(RuntimeError):
    """Raised when an agent is asked to operate on the wrong company's data."""


def _check_company_match(state: CompanyState, expected: Company) -> None:
    if state.company != expected:
        raise IsolationViolation(
            f"isolation violation: state belongs to Company {state.company} "
            f"but the agent expected Company {expected}"
        )


def _filter_hits_to_company(hits: List[RetrievalHit], company: Company) -> List[RetrievalHit]:
    """Defence-in-depth: even if the caller hands us mixed hits, drop any
    whose `company` field doesn't match."""
    return [h for h in hits if h.company == company]


# ---------- run state (process-local) ----------

class _RunStateRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: Dict[Company, AgentRunState] = {
            "A": AgentRunState(company="A", status="idle"),
            "B": AgentRunState(company="B", status="idle"),
        }

    def get(self, company: Company) -> AgentRunState:
        with self._lock:
            return self._states[company].model_copy(deep=True)

    def set(self, state: AgentRunState) -> None:
        with self._lock:
            self._states[state.company] = state

    def all(self) -> Dict[Company, AgentRunState]:
        with self._lock:
            return {c: s.model_copy(deep=True) for c, s in self._states.items()}

    def reset(self, company: Company) -> None:
        with self._lock:
            self._states[company] = AgentRunState(company=company, status="idle")


_states = _RunStateRegistry()


# ---------- main entry points ----------

def analyze_company(
    state: CompanyState,
    *,
    client: Optional[LLMClient] = None,
    queries: Optional[List[str]] = None,
) -> AgentAnalysis:
    """Run the agent for one company.

    Args:
        state: the CompanyState to analyze.
        client: optional LLMClient. If None, the default factory decides
                between stub and real client based on env vars.
        queries: optional list of retrieval queries. Defaults to a built-in
                set biased toward each section.

    Returns:
        AgentAnalysis — fully validated against the schema.

    Raises:
        IsolationViolation if the state's company label is unexpected.
        ValueError if no usable evidence pack can be built.
    """
    company = state.company
    _check_company_match(state, company)

    # Build retriever SCOPED to this state. The retriever refuses to return
    # any chunk whose id starts with a different company prefix.
    retriever = Retriever(state)

    qs = list(queries) if queries else default_queries()
    hits = retriever.evidence_pack(
        qs,
        top_k_chunks=EVIDENCE_TOP_K_CHUNKS,
        top_k_tables=EVIDENCE_TOP_K_TABLES,
    )
    hits = _filter_hits_to_company(hits, company)  # belt-and-braces

    if not hits:
        # No retrievable text — we still produce a fully-formed analysis
        # with "Not available in the provided report." everywhere, plus a
        # warning so the caller knows the agent ran on an empty corpus.
        return _empty_analysis(state, reason="no retrievable evidence in PDF")

    sys_prompt = system_prompt(company)
    usr_prompt = user_prompt(
        company=company,
        document_name=state.source.document_name,
        page_count=state.source.page_count,
        hits=hits,
    )

    if client is None:
        client = make_default_client()

    raw = client.complete(
        system=sys_prompt,
        user=usr_prompt,
        json_mode=True,
        response_schema=compact_agent_schema(),
    )
    parsed = coerce_llm_json(raw)

    if _is_compact_payload(parsed):
        # New compact contract: the model returns ref IDs only; we expand
        # them into full EvidenceRef objects from the retrieved hits.
        analysis = _expand_compact_analysis(parsed, hits, state)
    else:
        # Backward-compatible path for full-evidence payloads (tests/older
        # prompts). Keep the strict schema validation.
        analysis_dict = _normalise_analysis_shape(parsed, company)

        # Pre-fill document metadata BEFORE schema validation so the agent
        # can't accidentally omit a required field.
        analysis_dict["document_name"] = state.source.document_name
        analysis_dict["company_name"] = state.source.company_name or state.source.document_name
        analysis_dict["document_sha256"] = state.source.document_sha256
        analysis_dict["page_count"] = state.source.page_count

        analysis = AgentAnalysis.model_validate(analysis_dict)
        analysis = fill_company_metadata(
            analysis,
            company=company,
            document_name=state.source.document_name,
            document_sha256=state.source.document_sha256,
            page_count=state.source.page_count,
            company_name=state.source.company_name,
        )

    # Track what we actually consumed so the dashboard can show provenance.
    referenced_chunks = [h.id for h in hits if h.kind == "chunk"]
    referenced_tables = [h.id for h in hits if h.kind == "table"]
    extra_warnings: List[str] = []

    unresolved = analysis.references_resolved(state.chunks, state.tables)
    if unresolved:
        extra_warnings.append(
            f"{len(unresolved)} evidence ref(s) could not be resolved against the PDF: "
            + ", ".join(unresolved[:5])
        )

    analysis = analysis.model_copy(
        update={
            "referenced_chunk_ids": referenced_chunks,
            "referenced_table_ids": referenced_tables,
            "warnings": list(analysis.warnings) + extra_warnings,
        }
    )
    return analysis


def run_analysis_for(
    state_a: Optional[CompanyState],
    state_b: Optional[CompanyState],
    *,
    client: Optional[LLMClient] = None,
    on_progress: Optional[Callable[[Company, str], None]] = None,
) -> Dict[Company, Optional[AgentAnalysis]]:
    """Run Agent A and Agent B in sequence. Both share the same `client`.

    Each agent operates on its OWN state only. The `client` is the only
    shared resource (because it owns the HTTP connection pool); we pass it
    to both run calls, never any state.
    """
    results: Dict[Company, Optional[AgentAnalysis]] = {"A": None, "B": None}
    for company, state in (("A", state_a), ("B", state_b)):
        if state is None:
            if on_progress:
                on_progress(company, "skipped: no PDF uploaded for this company")
            continue
        _mark(company, "running")
        if on_progress:
            on_progress(company, "running")
        try:
            analysis = analyze_company(state, client=client)
        except Exception as exc:  # noqa: BLE001
            _mark(company, "failed", error=str(exc))
            if on_progress:
                on_progress(company, f"failed: {exc}")
            continue
        _mark(company, "completed", analysis=analysis)
        results[company] = analysis
        if on_progress:
            on_progress(company, "completed")
    return results


# ---------- run-state accessors ----------

def get_state(company: Company) -> AgentRunState:
    return _states.get(company)


def all_states() -> Dict[Company, AgentRunState]:
    return _states.all()


def reset_state(company: Company) -> None:
    _states.reset(company)
    runtime_state.clear(f"agent_{company}")


# ---------- helpers ----------

def _mark(company: Company, status: str, *, analysis: Optional[AgentAnalysis] = None, error: Optional[str] = None) -> None:
    prev = _states.get(company)
    now = time.time()
    new = AgentRunState(
        company=company,
        status=status,  # type: ignore[arg-type]
        started_at=prev.started_at if prev.started_at is not None and status == "running" else now,
        completed_at=now if status in ("completed", "failed") else prev.completed_at,
        error=error,
        analysis=analysis,
    )
    _states.set(new)
    if status in ("completed", "failed"):
        runtime_state.save(f"agent_{company}", new.model_dump(mode="json"))
    else:
        # A fresh run supersedes any previously saved completed result.
        runtime_state.clear(f"agent_{company}")


def _restore_states() -> None:
    """Load the last completed per-company analysis from disk, if any."""
    for company in ("A", "B"):
        data = runtime_state.load(f"agent_{company}")
        if not isinstance(data, dict):
            continue
        try:
            state = AgentRunState.model_validate(data)
        except Exception:  # noqa: BLE001 - stale/corrupt cache is non-fatal
            continue
        if state.status == "completed" and state.analysis is not None:
            _states.set(state)


_restore_states()


_UNAVAILABLE = "Not available in the provided report."

# Tolerate common key drift from small models.
_SECTION_ALIASES = {
    "company_overview": ("company_overview", "company_profile", "overview"),
    "financial_performance": ("financial_performance", "financials", "financial"),
    "operational_information": ("operational_information", "operations", "operational"),
    "strategic_information": (
        "strategic_information",
        "strategic_initiatives",
        "strategy",
    ),
    "business_information": ("business_information", "business_overview", "business"),
}


def _is_compact_payload(parsed: dict) -> bool:
    """True when the model used the compact ``refs`` contract."""
    if not isinstance(parsed, dict):
        return False
    for aliases in _SECTION_ALIASES.values():
        for key in aliases:
            section = parsed.get(key)
            if isinstance(section, dict) and "refs" in section:
                return True
    fp = parsed.get("financial_performance")
    if isinstance(fp, dict):
        for metric in fp.get("key_metrics") or []:
            if isinstance(metric, dict) and "refs" in metric:
                return True
    for group in ("strengths", "weaknesses", "risks", "important_observations"):
        for item in parsed.get(group) or []:
            if isinstance(item, dict) and "refs" in item:
                return True
    return False


def _pick_section(parsed: dict, name: str) -> dict:
    for key in _SECTION_ALIASES.get(name, (name,)):
        value = parsed.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _expand_compact_analysis(parsed: dict, hits: List[RetrievalHit], state: CompanyState) -> AgentAnalysis:
    """Expand a compact ``refs`` payload into a validated AgentAnalysis.

    The model only names evidence ids. Page numbers, document names, sha256
    and snippets always come from the retrieved hits, so citations cannot be
    hallucinated. Ungrounded bullets/metrics are dropped (with a warning)
    instead of failing the whole run.
    """
    company = state.company
    by_id = {hit.id: hit for hit in hits}
    warnings: List[str] = []

    def evidence_for(container: dict) -> List[EvidenceRef]:
        refs = container.get("refs")
        if refs is None:
            refs = container.get("ref_ids")
        if refs is None:
            raw_evidence = container.get("evidence")
            if isinstance(raw_evidence, list):
                refs = [
                    item.get("ref_id") if isinstance(item, dict) else item
                    for item in raw_evidence
                ]
        out: List[EvidenceRef] = []
        for ref in refs or []:
            if not isinstance(ref, str) or not ref.strip():
                continue
            hit = by_id.get(ref.strip())
            if hit is None:
                warnings.append(f"dropped unknown evidence ref {ref!r}")
                continue
            snippet = (hit.snippet or "").strip() or f"evidence from {hit.id}"
            out.append(
                EvidenceRef(
                    company=company,
                    document_name=hit.document_name,
                    document_sha256=hit.document_sha256,
                    page_number=max(1, int(hit.page_number)),
                    kind=hit.kind,  # type: ignore[arg-type]
                    ref_id=hit.id,
                    snippet=snippet[:600],
                )
            )
        return out

    def section(name: str) -> dict:
        raw = _pick_section(parsed, name)
        summary = str(raw.get("summary") or "").strip()
        evidence = evidence_for(raw)
        if not summary:
            summary = _UNAVAILABLE
        elif not evidence:
            warnings.append(f"{name} summary had no valid evidence refs")
        return {"summary": summary, "evidence": evidence}

    fp_raw = _pick_section(parsed, "financial_performance")
    fp_summary = str(fp_raw.get("summary") or "").strip() or _UNAVAILABLE
    fp_evidence = evidence_for(fp_raw)
    metrics: List[dict] = []
    for item in fp_raw.get("key_metrics") or []:
        if not isinstance(item, dict):
            continue
        metric = str(item.get("metric") or "").strip()
        value = str(item.get("value_text") or "").strip()
        if not metric or not value:
            continue
        item_evidence = evidence_for(item)
        if "not available" not in value.lower() and not item_evidence:
            warnings.append(f"dropped ungrounded financial metric {metric!r}")
            continue
        metrics.append(
            {
                "metric": metric,
                "value_text": value,
                "unit": item.get("unit") or None,
                "year_or_period": item.get("year_or_period") or None,
                "evidence": item_evidence,
            }
        )

    def bullets(name: str) -> List[dict]:
        out: List[dict] = []
        for item in parsed.get(name) or []:
            if not isinstance(item, dict):
                continue
            point = str(item.get("point") or item.get("claim") or "").strip()
            if not point:
                continue
            item_evidence = evidence_for(item)
            if "not available" not in point.lower() and not item_evidence:
                warnings.append(f"dropped ungrounded {name} item")
                continue
            out.append({"point": point, "evidence": item_evidence})
        return out

    model_warnings = [
        str(w) for w in (parsed.get("warnings") or []) if isinstance(w, (str, int, float))
    ]
    data = {
        "company": company,
        "company_name": state.source.company_name or state.source.document_name,
        "document_name": state.source.document_name,
        "document_sha256": state.source.document_sha256,
        "page_count": state.source.page_count,
        "company_overview": section("company_overview"),
        "financial_performance": {
            "summary": fp_summary,
            "key_metrics": metrics,
            "evidence": fp_evidence,
        },
        "operational_information": section("operational_information"),
        "strategic_information": section("strategic_information"),
        "business_information": section("business_information"),
        "strengths": bullets("strengths"),
        "weaknesses": bullets("weaknesses"),
        "risks": bullets("risks"),
        "important_observations": bullets("important_observations"),
        "warnings": model_warnings + warnings,
    }
    return AgentAnalysis.model_validate(data)


def _empty_analysis(state: CompanyState, *, reason: str) -> AgentAnalysis:
    """Fallback when the retriever returns nothing. Marks every section
    unavailable and produces a valid AgentAnalysis."""
    company = state.company
    doc_name = state.source.document_name
    sha = state.source.document_sha256
    page_count = state.source.page_count

    unavailable = {
        "summary": "Not available in the provided report.",
        "evidence": [],
    }
    empty_block = unavailable.copy()
    return AgentAnalysis.model_validate(
        {
            "company": company,
            "company_name": state.source.company_name or doc_name,
            "document_name": doc_name,
            "document_sha256": sha,
            "page_count": page_count,
            "company_overview": empty_block,
            "financial_performance": {
                **empty_block,
                "key_metrics": [],
            },
            "operational_information": empty_block,
            "strategic_information": empty_block,
            "business_information": empty_block,
            "strengths": [],
            "weaknesses": [],
            "risks": [],
            "important_observations": [],
            "warnings": [reason],
        }
    )


def _normalise_analysis_shape(parsed: dict, company: Company) -> dict:
    """Tolerate minor shape drift from the LLM and coerce into the schema."""
    if not isinstance(parsed, dict):
        raise ValueError(f"agent returned non-dict payload: {parsed!r}")

    UNAVAILABLE = "Not available in the provided report."

    parsed.setdefault("company", company)
    parsed.setdefault("company_overview", {"summary": UNAVAILABLE, "evidence": []})
    parsed.setdefault("operational_information", {"summary": UNAVAILABLE, "evidence": []})
    parsed.setdefault("strategic_information", {"summary": UNAVAILABLE, "evidence": []})
    parsed.setdefault("business_information", {"summary": UNAVAILABLE, "evidence": []})

    # Coerce empty summaries to the unavailable marker so the schema's
    # `min_length=1` constraint passes even when the LLM returned "".
    for key in ("company_overview", "operational_information", "strategic_information", "business_information"):
        sec = parsed.get(key)
        if isinstance(sec, dict) and not (sec.get("summary") or "").strip():
            sec["summary"] = UNAVAILABLE

    fp = parsed.get("financial_performance")
    if not isinstance(fp, dict):
        fp = {"summary": UNAVAILABLE, "evidence": [], "key_metrics": []}
    if not (fp.get("summary") or "").strip():
        fp["summary"] = UNAVAILABLE
    fp.setdefault("evidence", [])
    fp.setdefault("key_metrics", [])
    parsed["financial_performance"] = fp

    for group in ("strengths", "weaknesses", "risks", "important_observations"):
        val = parsed.get(group)
        if not isinstance(val, list):
            parsed[group] = []

    parsed.setdefault("warnings", [])
    return parsed


__all__ = [
    "analyze_company",
    "run_analysis_for",
    "get_state",
    "all_states",
    "reset_state",
    "IsolationViolation",
]
