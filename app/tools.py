"""
Tools exposed to the agent. Each tool is a small, single-purpose function
wrapped with LangChain's @tool decorator so the LLM can call it via
function/tool calling. Only tools listed in ALLOWED_TOOLS (config.py) are
ever actually executed -- see governance.enforce_tool_allowlist.
"""

from __future__ import annotations

from typing import List

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import OPENAI_CHAT_MODEL
from app.governance import enforce_tool_allowlist
from app.rag_pipeline import retrieve

_llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0)


@tool
def document_search(query: str) -> str:
    """Search the ingested documents for passages relevant to `query`.
    Returns the top matching chunks with their source filenames."""
    enforce_tool_allowlist("document_search")
    hits = retrieve(query, k=4)
    if not hits:
        return "No relevant passages found."
    return "\n\n".join(
        f"[source: {h['source']}]\n{h['content']}" for h in hits
    )


class ExtractedFields(BaseModel):
    """Generic structured-extraction schema. Extend with domain-specific
    fields (invoice_number, dates, parties, amounts, etc.) as needed."""

    summary: str = Field(description="One-sentence summary of the passage.")
    key_entities: List[str] = Field(
        default_factory=list,
        description="Names, organizations, dates, or figures mentioned.",
    )
    action_items: List[str] = Field(
        default_factory=list,
        description="Any action items or obligations mentioned, if present.",
    )


@tool
def extract_structured_info(passage: str) -> str:
    """Extract a structured summary (entities, action items) from a block
    of text using the LLM's structured-output mode."""
    enforce_tool_allowlist("extract_structured_info")
    structured_llm = _llm.with_structured_output(ExtractedFields)
    result: ExtractedFields = structured_llm.invoke(
        f"Extract structured information from this passage:\n\n{passage}"
    )
    return result.model_dump_json(indent=2)


AVAILABLE_TOOLS = [document_search, extract_structured_info]
