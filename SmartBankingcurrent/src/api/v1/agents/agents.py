import json
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from src.api.v1.schemas.query_schema import AIResponse
from src.api.v1.states.rag_state import RAGState
from src.core.db import get_sql_database

# IMPORTANT:
# Keep your existing vector-search import here.
# Change this import path to the exact path used in your project.
from src.api.v1.tools.vector_search_tool import vector_search_node


load_dotenv()


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def _get_llm():
    return ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ---------------------------------------------------------------------------
# QUERY CONTEXTUALIZATION
# ---------------------------------------------------------------------------

def contextualize_query_node(state: RAGState) -> RAGState:
    """Rewrite a follow-up question into a standalone question using recent history."""
    history = state.get("chat_history", [])
    current_query = state.get("query", "").strip()

    if not history:
        return {**state, "standalone_query": current_query}

    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You rewrite the latest user question into a standalone banking question.
Use the previous conversation only to resolve references such as it, its, they, that,
this, previous one, and similar follow-up references.
Do not answer the question. Do not add facts that are not present.
If the current question is already standalone, return it unchanged.
Return only the rewritten question.""",
        ),
        (
            "human",
            "Previous conversation:\n{history}\n\nCurrent question:\n{query}",
        ),
    ])

    result = (prompt | llm).invoke({
        "history": _format_history(history),
        "query": current_query,
    })
    standalone_query = result.content.strip()

    print(f"[contextualize_query_node] original={current_query}")
    print(f"[contextualize_query_node] standalone={standalone_query}")

    return {**state, "standalone_query": standalone_query or current_query}


# ---------------------------------------------------------------------------
# ROUTER
# ---------------------------------------------------------------------------

class RouteDecision(BaseModel):
    route: Literal["VECTOR_DB", "RDBMS", "GENERAL", "OUT_OF_SCOPE"]
    reason: str


def router_node(state: RAGState) -> RAGState:
    llm = _get_llm()
    structured_llm = llm.with_structured_output(RouteDecision)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are the routing controller for FinAssist, a STRICT banking-only assistant.

Choose exactly one route.

ROUTE = GENERAL
Use GENERAL only for greetings, thanks, goodbye, questions about FinAssist's
capabilities, and basic banking concepts that do not require customer records
or document retrieval (for example: what is a savings account, FD, or credit card?).

ROUTE = RDBMS
Use RDBMS only for real structured banking records: account balances/details,
transactions, loans, outstanding amounts, fixed deposits, credit cards,
customer financial records, and calculations over those records.
Allowed tables: accounts, transactions, loan_accounts, fixed_deposits,
credit_cards, card_transactions.

ROUTE = VECTOR_DB
Use VECTOR_DB for banking knowledge contained in uploaded documents: policies,
procedures, FAQs, eligibility criteria, required documents, product terms,
application processes, manuals, and product documentation.

ROUTE = OUT_OF_SCOPE
Use OUT_OF_SCOPE for anything unrelated to banking/financial services or outside
FinAssist's supported capabilities. Examples: recipes, ice cream, cooking,
sports, entertainment, travel, coding help, medical advice, politics, jokes,
and unrelated general-knowledge questions.

STRICT RULES:
1. Customer/account/transaction-specific data -> RDBMS.
2. Uploaded banking-document knowledge -> VECTOR_DB.
3. Basic banking concepts/greetings -> GENERAL.
4. Anything unrelated to banking -> OUT_OF_SCOPE.
5. Never route an unrelated question to VECTOR_DB because of a vaguely similar word.
6. Return exactly one route and a short reason.
""",
            ),
            (
                "human",
                "Conversation history:\n{history}\n\nQuestion:\n{query}",
            ),
        ]
    )

    chain = prompt | structured_llm

    decision = chain.invoke(
        {
            "query": state.get("standalone_query", state["query"]),
            "history": _format_history(state.get("chat_history", [])),
        }
    )

    print(
        f"[router_node] route={decision.route} "
        f"reason={decision.reason}"
    )

    return {
        **state,
        "route": decision.route,
    }


# ---------------------------------------------------------------------------
# ROUTING AFTER ROUTER
# ---------------------------------------------------------------------------

def route_after_router(state: RAGState) -> str:
    route = state.get("route")

    print(f"[route_after_router] Selected route: {route}")

    if route == "RDBMS":
        return "sql_generator"

    if route == "VECTOR_DB":
        return "vector_search"

    if route == "OUT_OF_SCOPE":
        return "out_of_scope_response"

    return "general_response"


# ---------------------------------------------------------------------------
# SQL GENERATOR
# ---------------------------------------------------------------------------

def sql_generator_node(state: RAGState) -> RAGState:
    print("About to generate NL2SQL")

    # IMPORTANT:
    # SQL errors are stored by sql_executor_node under query_feedback.
    feedback = state.get("query_feedback", "")

    question = state.get("standalone_query", state["query"])

    if feedback:
        question += (
            "\n\nPrevious SQL attempt failed with this error:\n"
            f"{feedback}\n\n"
            "Generate a corrected SQL query that fixes the error."
        )

    llm = _get_llm()

    # This DB connection is reached ONLY after the router selects RDBMS.
    db = get_sql_database()

    schema_info = db.get_table_info()

    sql_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a PostgreSQL expert generating SQL for a banking
database.

Given the database schema below, write ONE valid PostgreSQL
SELECT query that answers the user's question.

RULES:

- Return ONLY raw SQL.
- No explanation.
- No markdown.
- No backticks.
- No ```sql fences.
- Use only tables and columns present in the schema.
- NEVER generate INSERT.
- NEVER generate UPDATE.
- NEVER generate DELETE.
- NEVER generate DROP.
- NEVER generate ALTER.
- NEVER generate CREATE.
- Only SELECT queries are allowed.
- Always add LIMIT 50 unless the question asks for an aggregate.
- Do not invent tables or columns.
- Use PostgreSQL syntax.

Database schema:

{schema}
""",
            ),
            (
                "human",
                """
Conversation history:
{history}

Question:
{question}
""",
            ),
        ]
    )

    sql_chain = sql_prompt | llm

    raw_sql = sql_chain.invoke(
        {
            "schema": schema_info,
            "question": question,
            "history": _format_history(state.get("chat_history", [])),
        }
    )

    generated_sql = raw_sql.content.strip()

    # Remove accidental markdown fences if the model produces them.
    if generated_sql.startswith("```"):
        generated_sql = generated_sql.replace("```sql", "")
        generated_sql = generated_sql.replace("```", "")
        generated_sql = generated_sql.strip()

    print("======== GENERATED SQL ========")
    print(generated_sql)

    return {
        **state,
        "generated_sql": generated_sql,
        "query_feedback": "",
    }


# ---------------------------------------------------------------------------
# SQL EXECUTOR
# ---------------------------------------------------------------------------

def sql_executor_node(state: RAGState) -> RAGState:
    print("About to execute SQL")

    current_retries = state.get("attempts", 0)
    generated_sql = state.get("generated_sql", "")

    if not generated_sql:
        return {
            **state,
            "response": "Unable to generate SQL.",
            "attempts": current_retries + 1,
            "query_feedback": "No SQL query was generated.",
        }

    db = get_sql_database()

    try:
        sql_result = db.run(generated_sql)
        query_feedback = ""

        print("======== SQL EXECUTION SUCCESS ========")
        print(sql_result)

    except Exception as err:
        sql_result = f"Generated SQL execution error: {err}"
        query_feedback = str(err)

        print("======== SQL EXECUTION ERROR ========")
        print(query_feedback)

    return {
        **state,
        "response": sql_result,
        "sql_result": str(sql_result),
        "attempts": current_retries + 1,
        "query_feedback": query_feedback,
    }


# ---------------------------------------------------------------------------
# ROUTING AFTER SQL EXECUTION
# ---------------------------------------------------------------------------

def route_after_execution(state: RAGState) -> str:
    query_feedback = state.get("query_feedback")
    attempts = state.get("attempts", 0)

    if query_feedback and attempts < 3:
        print(
            f"[route_after_execution] SQL failed. "
            f"Retry {attempts}/3"
        )
        return "sql_generator"

    return "response_generator"


# ---------------------------------------------------------------------------
# RESPONSE GENERATOR FOR VECTOR DB + RDBMS
# ---------------------------------------------------------------------------

def _format_docs_for_llm(docs) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        parts.append(
            f"--- Retrieved chunk {i} ---\n"
            f"Source: {metadata.get('source_file', 'Unknown document')}\n"
            f"Page: {metadata.get('page_number', 'N/A')}\n"
            f"Section: {metadata.get('section', 'N/A')}\n"
            f"Chunk type: {metadata.get('content_type', 'N/A')}\n"
            f"Content:\n{doc.page_content}"
        )
    return "\n\n".join(parts)


def _build_citations(docs) -> list[dict]:
    citations = []
    seen = set()
    for doc in docs:
        metadata = doc.metadata or {}
        source = metadata.get("source_file") or metadata.get("document_name") or "Unknown document"
        page = metadata.get("page_number", "N/A")
        section = metadata.get("section") or "N/A"
        chunk_type = metadata.get("content_type") or metadata.get("chunk_type") or "N/A"
        key = (source, str(page), section)
        if key in seen:
            continue
        seen.add(key)
        citations.append({
            "source": source,
            "page": str(page),
            "section": section,
            "chunk_type": chunk_type,
            "score": metadata.get("rerank_score"),
        })
    return citations


def _format_history(history: list[dict]) -> str:
    if not history:
        return "No previous conversation."
    return "\n".join(
        f"{turn.get('role', 'user').upper()}: {turn.get('content', '')}"
        for turn in history[-10:]
    )


def response_generator_node(state: RAGState) -> RAGState:
    query = state.get("query", "")
    sql = state.get("generated_sql", "")
    route = state.get("route")
    history = state.get("chat_history", [])

    if route == "RDBMS":
        result = state.get("sql_result", "")
        docs = []
    else:
        docs = state.get("reranked_docs", []) or state.get("retrieved_docs", [])
        result = _format_docs_for_llm(docs)

    llm = _get_llm()
    structured_llm = llm.with_structured_output(AIResponse)

    # Detect whether this was an RDBMS response.
    route = state.get("route")

    if route == "RDBMS":
        source_instruction = """
The answer is based on structured banking database data.

Set:
- policy_citations = "N/A"
- page_no = "N/A"
- document_name = "FinNexus AI DB"
"""

        human_content = """
Conversation history:
{history}

Question:
{query}

SQL Used:
{sql}

SQL Results:
{result}
"""

    else:
        source_instruction = """
The answer is based on retrieved banking document knowledge.

Use only the retrieved information. Do not invent information from outside the documents.
If the retrieved information does not answer the question, say the information is not
available in the uploaded banking documents.
Preserve relevant document/page information when available.
"""

        human_content = """
Conversation history:
{history}

Question:
{query}

Retrieved Information:
{result}
"""

    nl_answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"""
You are the final response generator for an intelligent
BFSI assistant.

Answer the user's question accurately using the supplied
information.

Be concise, clear and professional.

Do not invent information.

{source_instruction}
""",
            ),
            (
                "human",
                human_content,
            ),
        ]
    )

    nl_chain = nl_answer_prompt | structured_llm

    answer = nl_chain.invoke(
        {
            "query": query,
            "sql": sql,
            "result": result,
            "history": _format_history(history),
        }
    )

    response = answer.model_dump()

    if route == "VECTOR_DB":
        response["citations"] = _build_citations(docs)
        if docs:
            first = docs[0].metadata or {}
            response["page_no"] = str(first.get("page_number", "N/A"))
            response["document_name"] = first.get("source_file", "N/A")

    if route == "RDBMS":
        response["policy_citations"] = "N/A"
        response["page_no"] = "N/A"
        response["document_name"] = "FinNexus AI DB"
        response["sql_query_executed"] = sql
        response["citations"] = []

    print("[response_generator_node] Answer generated.")

    return {
        **state,
        "generated_sql": sql,
        "sql_result": str(result),
        "response": response,
    }


# ---------------------------------------------------------------------------
# GENERAL RESPONSE
# ---------------------------------------------------------------------------

def general_response_node(state: RAGState) -> RAGState:
    """
    Handles greetings and casual conversation.

    IMPORTANT:
    This node does NOT connect to either the Vector DB
    or the RDBMS.
    """

    print("[general_response_node] Handling general conversation")

    llm = _get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are the conversational assistant for FinNexus AI,
an intelligent BFSI assistant.

Handle only greetings, thanks, and basic banking concepts/capabilities.
Examples: what is a savings account, what is an FD, what is a credit card,
or what kinds of banking questions FinAssist can answer.
Keep responses concise.
Do not answer unrelated topics such as recipes, cooking, ice cream, sports,
travel, entertainment, coding, medical questions, or politics.
Do not perform database queries.
Do not claim to have retrieved banking data.
""",
            ),
            (
                "human",
                "{query}",
            ),
        ]
    )

    chain = prompt | llm

    answer = chain.invoke(
        {
            "query": state["query"],
        }
    )
    response = {
        "query": state["query"],
        "answer": answer.content,
        "policy_citations": "N/A",
        "page_no": "N/A",
        "document_name": "N/A",
        "citations": [],
    }
   

    return {
        **state,
        "response": response,
    }


# ---------------------------------------------------------------------------
# OUT-OF-SCOPE RESPONSE
# ---------------------------------------------------------------------------

def out_of_scope_response_node(state: RAGState) -> RAGState:
    return {
        **state,
        "response": {
            "query": state.get("query", ""),
            "answer": (
                "I’m FinAssist, a banking assistant. I can help with banking "
                "products, policies, account and transaction information, loans, "
                "cards, fixed deposits, and questions from uploaded banking documents."
            ),
            "policy_citations": "N/A",
            "page_no": "N/A",
            "document_name": "N/A",
            "citations": [],
        },
    }


# ---------------------------------------------------------------------------
# GRAPH
# ---------------------------------------------------------------------------

def build_rag_graph():
    workflow = StateGraph(RAGState)

    # Query contextualization -> router
    workflow.add_node("contextualize_query", contextualize_query_node)
    workflow.add_node("router", router_node)

    # RDBMS path
    workflow.add_node("sql_generator", sql_generator_node)
    workflow.add_node("sql_execution", sql_executor_node)

    # Vector DB path
    workflow.add_node("vector_search", vector_search_node)

    # Final response
    workflow.add_node("response_generator", response_generator_node)

    # General conversation path
    workflow.add_node("general_response", general_response_node)
    workflow.add_node("out_of_scope_response", out_of_scope_response_node)

    # Entry point
    workflow.set_entry_point("contextualize_query")
    workflow.add_edge("contextualize_query", "router")

    # IMPORTANT:
    # Router now controls the backend.
    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "sql_generator": "sql_generator",
            "vector_search": "vector_search",
            "general_response": "general_response",
            "out_of_scope_response": "out_of_scope_response",
        },
    )

    # -----------------------------------------------------------------------
    # RDBMS
    # -----------------------------------------------------------------------

    workflow.add_edge(
        "sql_generator",
        "sql_execution",
    )

    workflow.add_conditional_edges(
        "sql_execution",
        route_after_execution,
        {
            "sql_generator": "sql_generator",
            "response_generator": "response_generator",
        },
    )

    # -----------------------------------------------------------------------
    # VECTOR DB
    # -----------------------------------------------------------------------

    workflow.add_edge(
        "vector_search",
        "response_generator",
    )

    # -----------------------------------------------------------------------
    # END NODES
    # -----------------------------------------------------------------------

    workflow.add_edge(
        "response_generator",
        END,
    )

    workflow.add_edge(
        "general_response",
        END,
    )

    workflow.add_edge(
        "out_of_scope_response",
        END,
    )

    search_agent = workflow.compile()

    # Generate graph visualization
    try:
        graph_image = search_agent.get_graph().draw_mermaid_png()

        with open("search_agent.png", "wb") as f:
            f.write(graph_image)

        print("[graph] search_agent.png generated.")

    except Exception as err:
        print(f"[graph] Visualization generation failed: {err}")

    return search_agent


# Compile graph
rag_graph = build_rag_graph()


# ---------------------------------------------------------------------------
# SYNCHRONOUS SEARCH
# ---------------------------------------------------------------------------

def run_search_agent(query: str, session_id: str | None = None, chat_history: list[dict] | None = None):
    print("============ INSIDE run_search_agent ============")
    print(f"[query] {query}")

    initial_state = {
        "query": query,
        "standalone_query": query,
        "session_id": session_id or "",
        "chat_history": chat_history or [],
        "retrieved_docs": [],
        "reranked_docs": [],
        "response": {},
        "route": "",
        "generated_sql": "",
        "sql_result": "",
        "query_feedback": "",
        "attempts": 0,
    }

    final_state = rag_graph.invoke(initial_state)
    response = final_state["response"]
    response["route"] = final_state.get("route")
    response["session_id"] = session_id
    return response


# ---------------------------------------------------------------------------
# STREAMING SEARCH
# ---------------------------------------------------------------------------

async def run_search_agent_stream(query: str, session_id: str | None = None, chat_history: list[dict] | None = None):
    print("============ INSIDE run_search_agent_stream ============")
    print(f"[query] {query}")

    initial_state = {
        "query": query,
        "standalone_query": query,
        "session_id": session_id or "",
        "chat_history": chat_history or [],
        "retrieved_docs": [],
        "reranked_docs": [],
        "response": {},
        "route": "",
        "generated_sql": "",
        "sql_result": "",
        "query_feedback": "",
        "attempts": 0,
    }

    async for event in rag_graph.astream_events(
        initial_state,
        version="v1",
    ):
        kind = event["event"]

        print(kind)

        if kind == "on_chat_model_stream":
            content = event["data"]["chunk"].content

            if content:
                yield (
                    f"data: "
                    f"{json.dumps({'token': content})}"
                    f"\n\n"
                )

    yield "data: [DONE]\n\n"
