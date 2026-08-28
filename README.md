# AI Document Intelligence & RAG Agent

A Python RAG (Retrieval-Augmented Generation) service with an agentic
workflow: it ingests documents, embeds and indexes them in FAISS,
retrieves relevant context for a question, and uses an LLM with
tool/function calling (via LangGraph) to produce grounded, cited answers.

Built to be genuinely run and understood before it goes on a resume —
every piece here maps to something you should be able to explain and
demo live.

## Stack

- **Python 3.11**
- **LangChain** — document loading, splitting, embeddings, LLM wrapper
- **LangGraph** — agent orchestration (ReAct-style tool-calling loop)
- **FAISS** — local vector store for retrieval
- **OpenAI API** — chat model + embeddings (swap in `rag_pipeline.py` /
  `agent.py` for another provider — the rest of the app doesn't care)
- **FastAPI** — REST API (`/upload`, `/ask`)
- **LangSmith** — tracing + evaluation
- **Governance layer** — input validation, prompt-injection screening,
  API-key access control, tool allow-listing, audit logging, and a
  human-approval gate for sensitive actions

## Project structure

```
rag_agent_project/
├── app/
│   ├── main.py          # FastAPI app + endpoints
│   ├── agent.py         # LangGraph agent (ReAct loop)
│   ├── rag_pipeline.py  # ingestion, chunking, embeddings, FAISS
│   ├── tools.py         # document_search, extract_structured_info
│   ├── governance.py    # validation, injection screen, access control, audit log
│   └── config.py        # env vars, LangSmith wiring, allow-lists
├── eval_agent.py         # LangSmith evaluation harness
├── requirements.txt
├── .env.example
├── Dockerfile
└── sample_docs/          # put a .pdf or .txt here to test with
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and add your real OPENAI_API_KEY and LANGCHAIN_API_KEY
```

## Run

```bash
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive Swagger UI.

### Ingest a document

```bash
curl -X POST http://localhost:8000/upload \
  -H "x-api-key: change-me-dev-key" \
  -F "file=@sample_docs/sample.txt"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "x-api-key: change-me-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

## Observability with LangSmith

Once `LANGCHAIN_API_KEY` is set, every agent run is automatically traced.
Open [smith.langchain.com](https://smith.langchain.com), select the
`ai-document-intelligence-rag-agent` project, and you'll see:

- The full ReAct loop (agent → tool calls → agent → final answer)
- Latency per step
- Token usage per LLM call

## Evaluation

`eval_agent.py` builds a small LangSmith dataset and runs an LLM-as-judge
evaluator to score whether answers stay grounded in retrieved content.
Fill in real question/answer pairs for whatever you've ingested, then:

```bash
python eval_agent.py
```

Results appear under "Experiments" in the LangSmith UI.

## Governance controls (what's actually implemented)

| Control | Where | What it does | What it doesn't do |
|---|---|---|---|
| Input validation | `governance.validate_question` | Rejects empty/oversized input | Doesn't understand semantics |
| Prompt-injection screen | `governance.screen_for_prompt_injection` | Regex heuristic for common injection phrasing | Not a complete defense — pair with tool allow-listing |
| Access control | `governance.require_api_key` | Shared-secret header check on write endpoints | Not real auth (no per-user identity) — swap for OAuth2/JWT in production |
| Restricted tool permissions | `governance.enforce_tool_allowlist` | Refuses any tool call outside the explicit allow-list | Doesn't validate tool *arguments* |
| Audit logging | `governance.audit_log` | Structured JSON log of every governed action | Local file only — ship to a real log sink in production |
| Human approval gate | `governance.require_human_approval` | Sensitive actions (e.g. clearing the index) require an explicit `approved=true` flag | Approval isn't cryptographically verified — add real auth for production use |

Being upfront about these limits is deliberate — it's more defensible in
an interview than implying this is production-hardened security.

## Provider-agnostic design

`rag_pipeline.py` and `agent.py` isolate the only two places that know
about OpenAI specifically (`OpenAIEmbeddings`, `ChatOpenAI`). Swapping to
Gemini/Anthropic/another provider means changing those two imports —
nothing in `main.py`, `tools.py`, or `governance.py` needs to change.

## Docker

```bash
docker build -t rag-agent .
docker run -p 8000:8000 --env-file .env rag-agent
```
