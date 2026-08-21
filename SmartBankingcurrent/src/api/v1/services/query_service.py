from src.api.v1.agents.agents import run_search_agent


def query_documents(query: str, session_id: str | None = None, chat_history=None):
    print(f"[query_service] session_id={session_id} query={query}")
    return run_search_agent(
        query=query,
        session_id=session_id,
        chat_history=chat_history or [],
    )
