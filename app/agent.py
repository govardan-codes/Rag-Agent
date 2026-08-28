"""
LangGraph agent definition.

Graph shape (classic ReAct loop):

    START -> agent -> (has tool calls?) -> tools -> agent -> ... -> END
                    -> (no tool calls)   -> END

The agent node is just the LLM with tools bound to it via
`.bind_tools(...)`. The tools node executes whichever tools the LLM asked
for and feeds the results back in as ToolMessages, so the loop can run
multiple retrieval/extraction steps before producing a final answer.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.config import OPENAI_CHAT_MODEL
from app.tools import AVAILABLE_TOOLS

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a document intelligence assistant. Answer questions using "
        "ONLY the information you retrieve via the document_search tool. "
        "If the documents don't contain the answer, say so explicitly -- "
        "never fabricate information. When useful, call "
        "extract_structured_info to pull out entities or action items. "
        "Always mention which source file(s) your answer is grounded in."
    )
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


_llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0)
_llm_with_tools = _llm.bind_tools(AVAILABLE_TOOLS)


def agent_node(state: AgentState) -> AgentState:
    messages = [SYSTEM_PROMPT, *state["messages"]]
    response = _llm_with_tools.invoke(messages)
    return {"messages": [response]}


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(AVAILABLE_TOOLS))

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition, {
        "tools": "tools",
        END: END,
    })
    graph.add_edge("tools", "agent")

    return graph.compile()


_compiled_graph = None


def get_agent():
    """Lazily compile the graph once and reuse it."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_agent_graph()
    return _compiled_graph


def ask_agent(question: str) -> dict:
    """Run the agent on a single question and return the final answer
    plus the full message trace (useful for debugging / LangSmith)."""
    agent = get_agent()
    result = agent.invoke({"messages": [("user", question)]})
    final_message = result["messages"][-1]
    return {
        "answer": final_message.content,
        "message_count": len(result["messages"]),
    }
