"""
Central configuration for the AI Document Intelligence & RAG Agent.

Loads environment variables and wires up LangSmith tracing so that
every LangChain / LangGraph run in this project is automatically traced
and visible in your LangSmith dashboard (https://smith.langchain.com).
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---- LLM provider ----
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ---- LangSmith (observability / evaluation) ----
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "ai-document-intelligence-rag-agent")

os.environ["LANGCHAIN_TRACING_V2"] = LANGCHAIN_TRACING_V2
os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT
if LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY

# ---- Storage ----
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "sample_docs")

# ---- Governance ----
# Simple shared-secret API key for access control on write/sensitive endpoints.
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "change-me-dev-key")

# Actions that require an explicit "human approval" flag before executing.
SENSITIVE_ACTIONS = {"delete_document", "clear_index"}

# Tools the agent is permitted to call. Anything not in this list is refused
# even if the LLM tries to call it — this is the "restricted tool
# permissions" control referenced in the governance requirements.
ALLOWED_TOOLS = {"document_search", "extract_structured_info"}

MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))

AUDIT_LOG_PATH = os.getenv("AUDIT_LOG_PATH", "audit.log")
