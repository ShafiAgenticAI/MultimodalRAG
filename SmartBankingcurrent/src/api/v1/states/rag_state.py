from typing import Any, TypedDict, List

from langchain_core.documents import Document


class RAGState(TypedDict, total=False):
    query: str
    standalone_query: str
    session_id: str
    chat_history: list[dict[str, str]]

    # Router decision
    route: str
    route_reason: str

    # Vector DB / RAG
    retrieved_docs: List[Document]
    reranked_docs: List[Document]

    # Final response
    response: dict[str, Any]

    # RDBMS / NL2SQL
    generated_sql: str
    sql_result: str
    query_feedback: str
    attempts: int
