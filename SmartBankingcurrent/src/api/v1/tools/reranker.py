"""Cohere reranker for the Smart Banking Assistant RAG pipeline."""

import os
from typing import List

import cohere
from langchain_core.documents import Document


DEFAULT_MODEL = "rerank-v3.5"
DEFAULT_TOP_N = 5


def rerank_documents(query: str, docs: List[Document], top_n: int = DEFAULT_TOP_N) -> List[Document]:
    """Rerank vector candidates and return the highest-scoring documents.

    Vector search intentionally retrieves a wider candidate set (20). Cohere
    then scores those candidates against the user's query and returns only the
    best `top_n` documents to the answer generator.
    """
    if not docs:
        return []

    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY is not set. Add it to your .env file to enable reranking.")

    model = os.getenv("COHERE_RERANK_MODEL", DEFAULT_MODEL)
    client = cohere.Client(api_key=api_key)

    documents = [doc.page_content for doc in docs]
    result = client.rerank(
        model=model,
        query=query,
        documents=documents,
        top_n=min(top_n, len(docs)),
        return_documents=False,
    )

    reranked: list[Document] = []
    for item in result.results:
        doc = docs[item.index]
        doc.metadata = dict(doc.metadata or {})
        doc.metadata["rerank_score"] = float(item.relevance_score)
        doc.metadata["retrieval_rank"] = item.index + 1
        reranked.append(doc)

    return reranked
