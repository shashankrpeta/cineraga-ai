"""app/agents/graph.py — LangGraph agent orchestrating the full recommendation pipeline.

Improvements:
- Added actor_filmography routing → cast_context_search
- Added director_search routing → cast_context_search
- Added viewing_context to state
- Better node organization
"""
from typing import Annotated, Dict, List, Literal, Optional, TypedDict
import operator

from langgraph.graph import StateGraph, END
from app.utils.logging import get_logger

logger = get_logger(__name__)


class MovieAgentState(TypedDict):
    # Input
    user_id: Optional[str]
    session_id: str
    query: str
    expanded_query: Optional[str]       # LLM-expanded version for better vector search
    fallback_message: Optional[str]     # Set when hard filters return zero results
    filters: Optional[Dict]
    top_k: int

    # Extracted by intent node
    intent: Optional[str]
    extracted_entities: Optional[Dict]

    # Loaded from DB
    memory_preferences: Optional[List[Dict]]

    # Retrieval results
    semantic_candidates: Optional[List[Dict]]
    cast_context_candidates: Optional[List[Dict]]

    # Final pipeline
    ranked_movies: Optional[List[Dict]]
    rag_context: Optional[str]
    final_response: Optional[str]

    # Flow control
    needs_followup: bool
    followup_question: Optional[str]
    errors: Annotated[List[str], operator.add]

    # Guardrails: one event per check that fired (input block, PII, ungrounded output)
    guardrail_events: Annotated[List[Dict], operator.add]


# ── Node functions ─────────────────────────────────────────────────────────────

def input_guardrail_node(state: MovieAgentState) -> Dict:
    """Block prompt attacks and denied topics before any retrieval or LLM call."""
    from app.services.guardrails import get_guardrail
    result = get_guardrail().check_input(state["query"])
    if result.blocked:
        logger.info(f"[Guardrail] Input blocked: {result.policy}")
        return {
            "intent": "blocked",
            "final_response": result.text,
            "ranked_movies": [],
            "guardrail_events": [result.event("input")],
        }
    return {}


def intent_node(state: MovieAgentState) -> Dict:
    from app.agents.intent_node import run_intent_node
    return run_intent_node(state)


def query_expansion_node(state: MovieAgentState) -> Dict:
    from app.agents.query_expansion_node import run_query_expansion
    return run_query_expansion(state)


def memory_retrieval_node(state: MovieAgentState) -> Dict:
    from app.agents.retrieval_node import run_memory_retrieval
    return run_memory_retrieval(state)


def semantic_search_node(state: MovieAgentState) -> Dict:
    from app.agents.retrieval_node import run_semantic_search
    return run_semantic_search(state)


def cast_context_search_node(state: MovieAgentState) -> Dict:
    from app.agents.retrieval_node import run_cast_context_search
    return run_cast_context_search(state)


def latest_movies_node(state: MovieAgentState) -> Dict:
    from app.agents.retrieval_node import run_latest_movies
    return run_latest_movies(state)


def ranking_node(state: MovieAgentState) -> Dict:
    from app.agents.ranking_node import run_ranking
    return run_ranking(state)


def rag_node(state: MovieAgentState) -> Dict:
    from app.agents.rag_node import run_rag
    return run_rag(state)


def response_node(state: MovieAgentState) -> Dict:
    from app.agents.response_node import run_response
    return run_response(state)


def memory_update_node(state: MovieAgentState) -> Dict:
    from app.agents.retrieval_node import run_memory_update
    return run_memory_update(state)


# ── Routing ────────────────────────────────────────────────────────────────────

def route_after_input_guardrail(state: MovieAgentState) -> Literal["blocked", "continue"]:
    return "blocked" if state.get("intent") == "blocked" else "continue"


def route_query(state: MovieAgentState) -> Literal[
    "semantic_search",
    "cast_context_search",
    "latest_movies",
    "memory_update_only",
]:
    """Decide retrieval path based on detected intent."""
    intent = state.get("intent", "recommendation")
    entities = state.get("extracted_entities") or {}

    # Pure preference update — no search needed
    if intent == "preference_update":
        return "memory_update_only"

    # Latest releases — sorted by date
    if intent == "latest_release":
        return "latest_movies"

    # Actor filmography or director search — direct DB lookup
    if intent in ("actor_filmography", "director_search"):
        return "cast_context_search"

    # Partial memory lookup — user forgot movie name
    if intent == "partial_memory_lookup":
        return "cast_context_search"

    # Any query with actor names or role clues → cast context first
    has_actor_clues = bool(
        entities.get("actors") or
        entities.get("role_context") or
        entities.get("directors")
    )
    if has_actor_clues:
        return "cast_context_search"

    return "semantic_search"


# ── Graph construction ─────────────────────────────────────────────────────────

def build_agent_graph() -> StateGraph:
    g = StateGraph(MovieAgentState)

    # Register all nodes
    g.add_node("input_guardrail_node", input_guardrail_node)
    g.add_node("intent_node", intent_node)
    g.add_node("query_expansion_node", query_expansion_node)
    g.add_node("memory_retrieval_node", memory_retrieval_node)
    g.add_node("semantic_search_node", semantic_search_node)
    g.add_node("cast_context_search_node", cast_context_search_node)
    g.add_node("latest_movies_node", latest_movies_node)
    g.add_node("ranking_node", ranking_node)
    g.add_node("rag_node", rag_node)
    g.add_node("response_node", response_node)
    g.add_node("memory_update_node", memory_update_node)

    # Entry point: input guardrail → (blocked → END) | intent
    g.set_entry_point("input_guardrail_node")
    g.add_conditional_edges(
        "input_guardrail_node",
        route_after_input_guardrail,
        {"blocked": END, "continue": "intent_node"},
    )

    # intent → query expansion → memory load
    g.add_edge("intent_node", "query_expansion_node")
    g.add_edge("query_expansion_node", "memory_retrieval_node")

    # Route after memory load
    g.add_conditional_edges(
        "memory_retrieval_node",
        route_query,
        {
            "semantic_search": "semantic_search_node",
            "cast_context_search": "cast_context_search_node",
            "latest_movies": "latest_movies_node",
            "memory_update_only": "memory_update_node",
        },
    )

    # Cast context → also run semantic for additional coverage
    # (except for actor_filmography where we want exact DB results only)
    g.add_edge("cast_context_search_node", "semantic_search_node")

    # All search paths → ranking
    g.add_edge("semantic_search_node", "ranking_node")
    g.add_edge("latest_movies_node", "ranking_node")

    # Ranking → RAG → response → memory update → end
    g.add_edge("ranking_node", "rag_node")
    g.add_edge("rag_node", "response_node")
    g.add_edge("response_node", "memory_update_node")
    g.add_edge("memory_update_node", END)

    return g.compile()


# Singleton compiled agent
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        logger.info("Compiling LangGraph agent...")
        _agent = build_agent_graph()
        logger.info("Agent compiled and ready.")
    return _agent


async def run_agent(
    query: str,
    session_id: str,
    user_id: Optional[str] = None,
    filters: Optional[Dict] = None,
    top_k: int = 5,
) -> MovieAgentState:
    """Public entry point — runs the full agent pipeline."""
    initial_state: MovieAgentState = {
        "user_id": user_id,
        "session_id": session_id,
        "query": query,
        "expanded_query": None,
        "fallback_message": None,
        "filters": filters or {},
        "top_k": top_k,
        "intent": None,
        "extracted_entities": None,
        "memory_preferences": None,
        "semantic_candidates": None,
        "cast_context_candidates": None,
        "ranked_movies": None,
        "rag_context": None,
        "final_response": None,
        "needs_followup": False,
        "followup_question": None,
        "errors": [],
        "guardrail_events": [],
    }
    agent = get_agent()
    final_state = await agent.ainvoke(initial_state)
    return final_state
