"""Comparator prompts + JSON-coercion helpers.

The comparator runs a SINGLE LLM call on a JSON-mode completion. The
prompt renders two already-produced analyses (one for Company A, one
for Company B) and asks the model to produce a structured comparison.

The prompt explicitly tells the model to:

  * tag direct quotes as ``kind='fact'``
  * tag comparisons derived from those facts as ``kind='derived'``
  * tag AI-interpretive commentary as ``kind='insight'``
  * never fabricate numbers — use the literal sentinel
    ``"Not available in the provided reports."``
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from app.agents.schemas import AgentAnalysis


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


def comparative_system_prompt() -> str:
    return (
        "You are the COMPARATIVE ANALYSIS engine for two annual reports. "
        "Company A and Company B have already been analysed independently. "
        "Your job is to compare them.\n\n"
        "Rules you MUST follow:\n"
        "  1. Every factual claim about a company must carry an evidence ref "
        "pointing back to that company's PDF (company, document_name, page_number, ref_id, snippet).\n"
        "  2. NEVER invent financial numbers. If a metric isn't in either report, "
        "use the literal string: 'Not available in the provided reports.'\n"
        "  3. Tag every evidence ref with one of:\n"
        "       'fact'    — directly quoted from the source.\n"
        "       'derived' — comparison derived from facts on both sides.\n"
        "       'insight' — your interpretation; cannot be presented as fact.\n"
        "  4. Top-level insights must EITHER cite evidence OR be marked 'insight' with empty evidence.\n"
        "  5. Do not mix evidence between companies: an evidence ref for "
        "Company A must not be used to justify a Company B claim, and vice versa.\n"
        "  6. Output ONLY a single JSON object that matches the schema described below. "
        "No prose outside the JSON."
    )


def _company_label(company: Any) -> str:
    return str(getattr(company, "value", company))


def _ref_ids(evidence: List[Any]) -> List[str]:
    return [e.ref_id for e in evidence]


def _render_agent_for_prompt(label: str, analysis: AgentAnalysis) -> str:
    """Compact rendering of an AgentAnalysis for the comparator prompt.

    The old rendering embedded every full evidence object twice (once per
    claim), which pushed the prompt past the local model's context window.
    Here each claim carries only ``refs`` (ids), and every unique source is
    listed ONCE under ``sources`` with the metadata needed to expand it.
    """
    def section(sec: Any) -> Dict[str, Any]:
        return {"summary": sec.summary, "refs": _ref_ids(sec.evidence)}

    sources: Dict[str, Any] = {}
    for ev in analysis.cited_evidence():
        if ev.ref_id in sources:
            continue
        sources[ev.ref_id] = {
            "company": _company_label(ev.company),
            "page_number": ev.page_number,
            "kind": ev.kind,
            "snippet": (ev.snippet or "")[:160],
        }

    payload = {
        "label": label,
        "company": _company_label(analysis.company),
        "document_name": analysis.document_name,
        "company_name": analysis.company_name or analysis.document_name,
        "company_overview": section(analysis.company_overview),
        "financial_performance": {
            "summary": analysis.financial_performance.summary,
            "refs": _ref_ids(analysis.financial_performance.evidence),
            "key_metrics": [
                {
                    "metric": m.metric,
                    "value_text": m.value_text,
                    "unit": m.unit,
                    "year_or_period": m.year_or_period,
                    "refs": _ref_ids(m.evidence),
                }
                for m in analysis.financial_performance.key_metrics
            ],
        },
        "operational_information": section(analysis.operational_information),
        "strategic_information": section(analysis.strategic_information),
        "business_information": section(analysis.business_information),
        "strengths": [{"point": s.point, "refs": _ref_ids(s.evidence)} for s in analysis.strengths],
        "weaknesses": [{"point": w.point, "refs": _ref_ids(w.evidence)} for w in analysis.weaknesses],
        "risks": [{"point": r.point, "refs": _ref_ids(r.evidence)} for r in analysis.risks],
        "important_observations": [
            {"point": o.point, "refs": _ref_ids(o.evidence)}
            for o in analysis.important_observations
        ],
        "sources": sources,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def comparative_user_prompt(
    company_a: AgentAnalysis,
    company_b: AgentAnalysis,
) -> str:
    """Render the comparator user prompt.

    The prompt embeds the two analyses verbatim with their existing evidence
    refs. The model is asked to produce the comparative JSON described in the
    system prompt.
    """
    doc_a = _render_agent_for_prompt("A", company_a)
    doc_b = _render_agent_for_prompt("B", company_b)

    schema_hint = {
        "company_a_name": "string (use Company A's company_name)",
        "company_b_name": "string (use Company B's company_name)",
        "overview_comparison": {
            "a": {"summary": "string", "refs": ["<ref_id>"]},
            "b": {"summary": "string", "refs": ["<ref_id>"]},
            "narrative": "string (the comparison)",
            "narrative_kind": "'derived'|'insight'",
            "refs": ["<ref_id>"],
        },
        "financial_comparison": {
            "a": [{"metric": "...", "value_text": "...", "unit": "...", "year_or_period": "...", "refs": ["<ref_id>"]}],
            "b": [{"metric": "...", "value_text": "...", "unit": "...", "year_or_period": "...", "refs": ["<ref_id>"]}],
            "narrative": "string",
            "narrative_kind": "'derived'|'insight'",
            "refs": ["<ref_id>"],
        },
        # Same shape for operational / business / strategic comparisons.
        "trends": [{"title": "...", "description": "...", "kind": "'fact'|'derived'|'insight'", "refs": ["<ref_id>"]}],
        "key_differences": [{"title": "...", "description": "...", "kind": "...", "refs": ["<ref_id>"]}],
        "overall_comparative_insights": [{"title": "...", "claim": "...", "kind": "...", "refs": ["<ref_id>"]}],
        "warnings": ["..."],
    }

    return (
        "Compare the following two annual-report analyses and return ONE JSON object.\n\n"
        "====== Company A analysis ======\n"
        f"{doc_a}\n\n"
        "====== Company B analysis ======\n"
        f"{doc_b}\n\n"
        "====== Output schema (compact ref-id contract) ======\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        "Important reminders:\n"
        "  - Emit ONLY ref ids in `refs`; do NOT emit full evidence objects.\n"
        "    Use the ids listed in each analysis's `sources` map.\n"
        "  - Use 'kind':'fact' for direct quotes; 'kind':'derived' for comparison; "
        "'kind':'insight' for interpretation.\n"
        "  - A-side refs must come from Company A's sources; B-side refs from "
        "Company B's sources. Section narratives may cite either.\n"
        "  - If a metric is not in the source, set value_text to "
        "'Not available in the provided reports.' and refs to [].\n"
        "  - Be compact: one short sentence per summary/narrative, at most 1 "
        "metric per side, and at most 2 items in each of trends / "
        "key_differences / overall_comparative_insights.\n"
        "  - Output ONLY the JSON object, no prose.\n"
    )


_COMPANY_SCHEMA = {"type": "string", "enum": ["A", "B"]}
_KIND_SCHEMA = {"type": "string", "enum": ["fact", "derived", "insight"]}
_REFS_SCHEMA = {"type": "array", "items": {"type": "string"}}

_SIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "refs": _REFS_SCHEMA,
    },
    "required": ["summary", "refs"],
}

_SECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "a": _SIDE_SCHEMA,
        "b": _SIDE_SCHEMA,
        "narrative": {"type": "string"},
        "narrative_kind": _KIND_SCHEMA,
        "refs": _REFS_SCHEMA,
    },
    "required": ["a", "b", "narrative", "narrative_kind", "refs"],
}

_METRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "metric": {"type": "string"},
        "value_text": {"type": "string"},
        "unit": {"type": "string"},
        "year_or_period": {"type": "string"},
        "refs": _REFS_SCHEMA,
    },
    "required": ["metric", "value_text", "refs"],
}

_FINANCIAL_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {"type": "array", "items": _METRIC_SCHEMA},
        "b": {"type": "array", "items": _METRIC_SCHEMA},
        "narrative": {"type": "string"},
        "narrative_kind": _KIND_SCHEMA,
        "refs": _REFS_SCHEMA,
    },
    "required": ["a", "b", "narrative", "narrative_kind", "refs"],
}

_LIST_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "kind": _KIND_SCHEMA,
        "refs": _REFS_SCHEMA,
    },
    "required": ["title", "description", "kind", "refs"],
}

_INSIGHT_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "claim": {"type": "string"},
        "kind": _KIND_SCHEMA,
        "refs": _REFS_SCHEMA,
    },
    "required": ["title", "claim", "kind", "refs"],
}

_COMPARISON_SECTIONS = (
    "overview_comparison",
    "operational_comparison",
    "business_comparison",
    "strategic_comparison",
)


def compact_comparison_schema() -> Dict[str, Any]:
    """JSON schema for Ollama structured output (compact ref-id contract)."""
    properties: Dict[str, Any] = {
        "company_a_name": {"type": "string"},
        "company_b_name": {"type": "string"},
        "financial_comparison": _FINANCIAL_SCHEMA,
        "trends": {"type": "array", "items": _LIST_ITEM_SCHEMA},
        "key_differences": {"type": "array", "items": _LIST_ITEM_SCHEMA},
        "overall_comparative_insights": {
            "type": "array",
            "items": _INSIGHT_ITEM_SCHEMA,
        },
        "warnings": {"type": "array", "items": {"type": "string"}},
    }
    for key in _COMPARISON_SECTIONS:
        properties[key] = _SECTION_SCHEMA
    return {
        "type": "object",
        "properties": properties,
        "required": [
            "company_a_name",
            "company_b_name",
            *_COMPARISON_SECTIONS,
            "financial_comparison",
            "trends",
            "key_differences",
            "overall_comparative_insights",
            "warnings",
        ],
    }


def coerce_llm_json(raw: str) -> Dict[str, Any]:
    """Tolerate markdown fences / preamble around the JSON object."""
    if not isinstance(raw, str):
        raise ValueError(f"comparator returned non-string payload: {raw!r}")

    text = raw.strip()
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)

    m = JSON_FENCE_RE.search(text)
    if m:
        return json.loads(m.group(1))

    # Fallback: find the first {...} block.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError(f"could not extract JSON object from comparator output: {raw[:200]!r}")


def fill_comparison_metadata(
    obj: ComparativeAnalysisPatch,
    *,
    company_a_name: str,
    company_b_name: str,
) -> "ComparativeAnalysisPatch":
    """Stamp company names + the standard unavailable sentinel everywhere.

    ``ComparativeAnalysisPatch`` is an alias kept in this module so the
    public re-export below doesn't have to know the implementation type.
    The runner uses the real ``ComparativeAnalysis`` directly.
    """
    obj.company_a_name = company_a_name
    obj.company_b_name = company_b_name
    return obj


# Type alias used to document fill_comparison_metadata's intent above.
from app.comparator.schemas import ComparativeAnalysis as _ComparativeAnalysis  # noqa: E402

ComparativeAnalysisPatch = _ComparativeAnalysis  # noqa: E402
