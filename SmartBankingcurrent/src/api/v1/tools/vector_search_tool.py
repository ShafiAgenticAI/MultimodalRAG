from src.api.v1.states.rag_state import RAGState
from src.core.db import get_vector_store


def vector_search_node(state: RAGState):

    print("====== INSIDE vector_search_node: searching the vector db")

    vector_store = get_vector_store()

    docs = vector_store.similarity_search(state["query"], k=20)

    print("======= Retrieved Docs Count:", len(docs))

    for i, doc in enumerate(docs):

        print("\n==============================")
        print("DOC NUMBER:", i + 1)
        print("METADATA:")
        print(doc.metadata)

        print("\nCONTENT:")
        print(doc.page_content[:1000])

    return {**state, "retrieved_docs": docs}
