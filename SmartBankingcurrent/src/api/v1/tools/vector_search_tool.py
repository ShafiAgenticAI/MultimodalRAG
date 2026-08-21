from src.api.v1.states.rag_state import RAGState
from src.api.v1.tools.reranker import rerank_documents
from src.core.db import get_vector_store


VECTOR_CANDIDATES = 20
RERANK_TOP_N = 5


def vector_search_node(state: RAGState):
    print("====== INSIDE vector_search_node: searching the vector db")

    vector_store = get_vector_store()
    search_query = state.get("standalone_query") or state["query"]
    print(f"[vector_search_node] Search query: {search_query}")
    docs = vector_store.similarity_search(search_query, k=VECTOR_CANDIDATES)

    print("======= Retrieved Docs Count:", len(docs))

    for i, doc in enumerate(docs, start=1):
        print("\n==============================")
        print("DOC NUMBER:", i)
        print("METADATA:")
        print(doc.metadata)
        print("\nCONTENT:")
        print(doc.page_content[:500])

    # Rerank the 20 vector candidates down to the 5 most relevant chunks.
    reranked_docs = rerank_documents(
        query=search_query,
        docs=docs,
        top_n=RERANK_TOP_N,
    )

    print("======= Reranked Docs Count:", len(reranked_docs))
    for i, doc in enumerate(reranked_docs, start=1):
        print(
            f"[reranker] rank={i} score="
            f"{doc.metadata.get('rerank_score')} "
            f"source={doc.metadata.get('source_file')} "
            f"page={doc.metadata.get('page_number')}"
        )

    return {
        **state,
        "retrieved_docs": docs,
        "reranked_docs": reranked_docs,
    }
