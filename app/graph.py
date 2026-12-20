"""LangGraph query flow: retrieve, then refuse or generate an answer."""
from typing import TypedDict
from functools import lru_cache

from langgraph.graph import END, START, StateGraph
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from app.vector_store import get_vector_store
from app.rag import _PROMPT, _format_docs, _get_llm

NO_CONTEXT_ANSWER = "I don't know based on the company knowledge base."

class QueryState(TypedDict):
    question: str
    top_k: int
    category: str | None
    documents: list[Document]
    scores: list[float]
    answer: str

def retrieve(state: QueryState) -> dict:
    """Search the vector store and write matches into state."""
    vector_store = get_vector_store()
    filter_expression = {"category": {"$eq": state["category"]}} if state["category"] else None
    scored = vector_store.similarity_search_with_relevance_scores(state["question"], k=state["top_k"], filter=filter_expression)
    return {
        "documents": [doc for doc, _ in scored],
        "scores": [score for _, score in scored],
    }


def route_after_retrieve(state: QueryState) -> str:
    """Send empty retrievals to refuse; otherwise generate."""
    if state["documents"]:
        return "generate"
    return "refuse"


def refuse(state: QueryState) -> dict:
    """Set the fixed no-context answer without calling the LLM."""
    return {"answer": NO_CONTEXT_ANSWER}


def generate(state: QueryState) -> dict:
    """Run the LCEL prompt → LLM → string chain."""
    chain = _PROMPT | _get_llm() | StrOutputParser()
    answer = chain.invoke(
    {
        "context": _format_docs(state["documents"]),
        "question": state["question"],
    }
    )
    return {"answer": answer}

def build_graph():
    """Wire retrieve → refuse|generate and compile the graph."""
    graph = StateGraph(QueryState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("refuse", refuse)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "generate": "generate",
            "refuse": "refuse",
        },
    )
    graph.add_edge("refuse", END)
    graph.add_edge("generate", END)
    return graph.compile()

@lru_cache(maxsize=1)
def get_graph():
    """Return one compiled query graph for the process."""
    return build_graph()