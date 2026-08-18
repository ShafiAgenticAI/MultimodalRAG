from typing import TypedDict, List

from langchain_core.documents import Document


# State for the Agentic RAG system
class RAGState(TypedDict, total=False):
    query: str

    # Router decision
    route: str

    # Vector DB / RAG
    retrieved_docs: List[Document]
    reranked_docs: List[Document]

    # Final response
    response: dict

    # RDBMS / NL2SQL
    generated_sql: str
    sql_result: str
    query_feedback: str
    attempts: int
