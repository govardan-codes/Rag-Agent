"""
Governance controls for the RAG agent.

This module intentionally keeps each control simple and explicit so it's
easy to explain in an interview:

1. Input validation      -> validate_question()
2. Prompt-injection guard -> screen_for_prompt_injection()
3. Access control          -> require_api_key() (FastAPI dependency)
4. Restricted tool perms   -> enforce_tool_allowlist()
5. Audit logging           -> audit_log()
6. Human approval gate     -> require_human_approval()

None of these are meant to be "solved" security -- they're a defensible,
explainable baseline you can describe honestly: what it catches, and what
it doesn't.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone

from fastapi import Header, HTTPException, status

from app.config import (
    ALLOWED_TOOLS,
    AUDIT_LOG_PATH,
    MAX_QUESTION_CHARS,
    SENSITIVE_ACTIONS,
    SERVICE_API_KEY,
)

# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------

logger = logging.getLogger("rag_agent.audit")
logger.setLevel(logging.INFO)
_handler = logging.FileHandler(AUDIT_LOG_PATH)
_handler.setFormatter(logging.Formatter("%(message)s"))
if not logger.handlers:
    logger.addHandler(_handler)


def audit_log(event: str, **fields) -> None:
    """Write a structured, append-only audit record.

    Every governed action (upload, question, tool call, denial) should
    call this so there's a reconstructable trail of what the agent did
    and why.
    """
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    logger.info(json.dumps(record))


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class ValidationError(ValueError):
    pass


def validate_question(question: str) -> str:
    """Basic hygiene checks on user input before it reaches the LLM."""
    if not question or not question.strip():
        raise ValidationError("Question must not be empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValidationError(
            f"Question exceeds max length of {MAX_QUESTION_CHARS} characters."
        )
    return question.strip()


# ---------------------------------------------------------------------------
# Prompt-injection screening (heuristic, not a guarantee)
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    r"ignore (all|any|previous|prior) instructions",
    r"disregard (the )?system prompt",
    r"you are now",
    r"reveal (the )?system prompt",
    r"act as (an? )?(unrestricted|jailbroken|dan)",
    r"bypass (your )?(safety|guardrails|restrictions)",
    r"pretend (you|to) (have no|are not) (rules|restrictions)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def screen_for_prompt_injection(text: str) -> tuple[bool, str | None]:
    """Return (is_suspicious, matched_pattern).

    This is a heuristic first line of defense, not a complete solution --
    worth saying explicitly in an interview. Pair it with keeping the
    LLM's tool permissions minimal (enforce_tool_allowlist) so that even
    a successful injection has limited blast radius.
    """
    match = _INJECTION_RE.search(text)
    if match:
        return True, match.group(0)
    return False, None


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------

def require_api_key(x_api_key: str = Header(default="")) -> None:
    """FastAPI dependency enforcing a shared-secret API key.

    In production this would be replaced with real auth (OAuth2/JWT,
    per-user keys, rate limiting) -- this keeps the demo self-contained.
    """
    if x_api_key != SERVICE_API_KEY:
        audit_log("access_denied", reason="invalid_api_key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


# ---------------------------------------------------------------------------
# Restricted tool permissions
# ---------------------------------------------------------------------------

def enforce_tool_allowlist(tool_name: str) -> None:
    """Refuse to execute any tool the agent tries to call that isn't
    explicitly allow-listed, even if the LLM requests it."""
    if tool_name not in ALLOWED_TOOLS:
        audit_log("tool_denied", tool=tool_name)
        raise PermissionError(
            f"Tool '{tool_name}' is not in the allowed tool list."
        )


# ---------------------------------------------------------------------------
# Human-in-the-loop approval for sensitive actions
# ---------------------------------------------------------------------------

def require_human_approval(action: str, approved: bool) -> None:
    """Sensitive actions (e.g. deleting the index) must be explicitly
    approved by a human caller -- the agent cannot self-approve."""
    if action in SENSITIVE_ACTIONS and not approved:
        audit_log("approval_denied", action=action)
        raise PermissionError(
            f"Action '{action}' requires explicit human approval "
            f"(pass approved=true)."
        )
    audit_log("approval_granted", action=action, approved=approved)
