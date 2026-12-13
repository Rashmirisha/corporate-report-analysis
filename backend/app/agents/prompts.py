"""Prompt construction for Stage 2 agents.

Why a separate module?
- Keeps the agent runner focused on flow control.
- Lets us unit-test prompt content directly (so "agent A never sees
  company B's name in its prompt" can be asserted).
"""
from __future__ import annotations

from typing import List, Sequence

from app.agents.schemas import AgentAnalysis
from app.retrieval.retriever import RetrievalHit


# ---------- system prompt ----------

def system_prompt(company: str) -> str:
    return f"""You are Agent {company}, an independent analyst that specialises in
reading ONE annual report (the entire uploaded report for Company {company}).
You never receive any other company's report or analysis.

Your job: produce a structured, fully evidence-grounded JSON analysis.

Strict rules you MUST obey:

1. ONLY use facts present in the EVIDENCE PACK you are given. Do not use
   outside knowledge. Do not invent numbers, names, percentages, or claims.
2. Every claim MUST carry at least one evidence citation (page_number +
   ref_id from the evidence pack), except the literal string
   "Not available in the provided report." (used when a section is missing).
3. For financial metrics, the `value_text` field must be either an exact
   value as written in the source (do not round, do not infer) OR the
   exact string "Not available in the provided report.".
4. Cite the closest matching chunk or table. If a metric appears in a
   table, cite the table_id; if in prose, cite the chunk_id.
5. Never mention the other company by name. You do not know about them.
6. Output strictly valid JSON that matches the schema described below.
   No prose, no markdown fences, no commentary.
7. Be compact. Every section summary is at most 2 short sentences.
   Include at most 3 key_metrics and at most 2 items in each of
   strengths / weaknesses / risks / important_observations.
8. Copy `ref_id` and `page_number` EXACTLY from the evidence pack. Each
   claim/evidence object should cite one ref only (the closest match).
9. If the evidence pack does not support a section, use exactly
   "Not available in the provided report." with an empty evidence list.

JSON schema (exact keys; each ref is an id copied from the evidence pack):

{{
  "company_overview":          {{ "summary": "...", "refs": ["<id>"] }},
  "financial_performance":     {{
    "summary": "...",
    "refs": ["<id>"],
    "key_metrics": [
      {{ "metric": "...", "value_text": "...", "unit": "...", "year_or_period": "...", "refs": ["<id>"] }}
    ]
  }},
  "operational_information":   {{ "summary": "...", "refs": ["<id>"] }},
  "strategic_information":     {{ "summary": "...", "refs": ["<id>"] }},
  "business_information":      {{ "summary": "...", "refs": ["<id>"] }},
  "strengths":                 [{{ "point": "...", "refs": ["<id>"] }}],
  "weaknesses":                [{{ "point": "...", "refs": ["<id>"] }}],
  "risks":                     [{{ "point": "...", "refs": ["<id>"] }}],
  "important_observations":    [{{ "point": "...", "refs": ["<id>"] }}],
  "warnings":                  ["..."]
}}

Do NOT emit full evidence objects. Emit only the exact `id` strings shown in
the evidence pack. The system expands them into citations afterwards.
"""


# ---------- user prompt ----------

def user_prompt(company: str, document_name: str, page_count: int, hits: Sequence[RetrievalHit]) -> str:
    sections: List[str] = [
        f"Company: Company {company}",
        f"Document: {document_name}",
        f"Total pages: {page_count}",
        "",
        "Below is the EVIDENCE PACK — the only source you may use.",
        "Cite by ref_id exactly as shown.",
        "",
    ]
    if not hits:
        sections.append("(No evidence chunks were retrieved — every section should be marked unavailable.)")
        sections.append("")
    for i, hit in enumerate(hits, start=1):
        sections.append(
            f"--- EVIDENCE #{i} ---\n"
            f"id: {hit.id}\n"
            f"kind: {hit.kind}\n"
            f"page: {hit.page_number}\n"
            f"company: {hit.company}\n"
            f"document_name: {hit.document_name}\n"
            f"document_sha256: {hit.document_sha256}\n"
            f"snippet:\n{hit.snippet}\n"
        )

    sections.append("--- END EVIDENCE PACK ---")
    sections.append("")
    sections.append("Now produce the JSON analysis. Follow the schema. Cite every claim.")
    return "\n".join(sections)


# ---------- retrieval query construction ----------

# One query per top-level section. Each is biased toward the kind of content
# the agent needs to find in the report.
DEFAULT_QUERIES = [
    "company overview business description",
    "financial performance revenue profit margin",
    "balance sheet assets liabilities",
    "operations segments products services",
    "strategy growth expansion plans",
    "strengths competitive advantages",
    "weaknesses challenges concerns",
    "risks risk factors uncertainties",
    "important observations outlook",
]


def default_queries() -> List[str]:
    return list(DEFAULT_QUERIES)


# ---------- structured-output schema (Ollama `format`) ----------
# A compact contract: the model emits only ref ids, never full evidence
# objects. The runner expands ids into schema-valid EvidenceRef objects using
# the retrieved hits, so page/document metadata can never be hallucinated.

_SECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "refs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "refs"],
}

_BULLET_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "point": {"type": "string"},
            "refs": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["point", "refs"],
    },
}

_METRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "metric": {"type": "string"},
        "value_text": {"type": "string"},
        "unit": {"type": "string"},
        "year_or_period": {"type": "string"},
        "refs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["metric", "value_text", "refs"],
}


def compact_agent_schema() -> dict:
    """JSON schema for Ollama structured output (compact ref-id contract)."""
    return {
        "type": "object",
        "properties": {
            "company_overview": _SECTION_SCHEMA,
            "financial_performance": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "refs": {"type": "array", "items": {"type": "string"}},
                    "key_metrics": {"type": "array", "items": _METRIC_SCHEMA},
                },
                "required": ["summary", "refs", "key_metrics"],
            },
            "operational_information": _SECTION_SCHEMA,
            "strategic_information": _SECTION_SCHEMA,
            "business_information": _SECTION_SCHEMA,
            "strengths": _BULLET_SCHEMA,
            "weaknesses": _BULLET_SCHEMA,
            "risks": _BULLET_SCHEMA,
            "important_observations": _BULLET_SCHEMA,
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "company_overview",
            "financial_performance",
            "operational_information",
            "strategic_information",
            "business_information",
            "strengths",
            "weaknesses",
            "risks",
            "important_observations",
            "warnings",
        ],
    }


# ---------- post-processing helpers ----------

def coerce_llm_json(text: str) -> dict:
    """Parse LLM output into JSON. Tolerates markdown fences."""
    s = text.strip()
    if s.startswith("```"):
        # strip first fence line
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s[: -3]
    import json as _json

    try:
        return _json.loads(s)
    except _json.JSONDecodeError:
        # Last-ditch: locate the first '{' and last '}'
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            return _json.loads(s[start : end + 1])
        raise


def fill_company_metadata(analysis: AgentAnalysis, *, company: str, document_name: str, document_sha256: str, page_count: int, company_name: str | None = None) -> AgentAnalysis:
    """Make sure every EvidenceRef carries our company + doc metadata, even
    if the model forgot. Pydantic will then validate the rest."""
    sec_attrs = [
        "company_overview",
        "operational_information",
        "strategic_information",
        "business_information",
        "financial_performance",
    ]
    data = analysis.model_dump()
    data["company"] = company
    data["company_name"] = company_name or document_name
    data["document_name"] = document_name
    data["document_sha256"] = document_sha256
    data["page_count"] = page_count

    def fix_evidence(refs):
        for r in refs or []:
            if r.get("company") != company:
                r["company"] = company
            # Always stamp document metadata onto evidence refs: the source
            # of truth is the Stage-1 state, not whatever the LLM echoed back.
            r["document_name"] = document_name
            r["document_sha256"] = document_sha256
        return refs

    for attr in sec_attrs:
        sec = data.get(attr, {})
        if isinstance(sec, dict) and "evidence" in sec:
            sec["evidence"] = fix_evidence(sec.get("evidence", []))
        if attr == "financial_performance" and isinstance(sec, dict):
            for m in sec.get("key_metrics", []) or []:
                m["evidence"] = fix_evidence(m.get("evidence", []))

    for group_name in ("strengths", "weaknesses", "risks", "important_observations"):
        for entry in data.get(group_name, []) or []:
            entry["evidence"] = fix_evidence(entry.get("evidence", []))

    return AgentAnalysis.model_validate(data)


__all__ = [
    "system_prompt",
    "user_prompt",
    "default_queries",
    "compact_agent_schema",
    "coerce_llm_json",
    "fill_company_metadata",
]
