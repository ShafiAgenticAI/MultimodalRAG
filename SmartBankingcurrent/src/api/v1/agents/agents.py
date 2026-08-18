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
# ROUTER
# ---------------------------------------------------------------------------

class RouteDecision(BaseModel):
    route: Literal["VECTOR_DB", "RDBMS", "GENERAL"]
    reason: str


def router_node(state: RAGState) -> RAGState:
    llm = _get_llm()
    structured_llm = llm.with_structured_output(RouteDecision)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are the routing controller for an Agentic BFSI Assistant.

Your job is to decide which backend should answer the user's question.

ROUTE = GENERAL

Use GENERAL for:
- Hi
- Hello
- Hey
- Good morning
- Good evening
- Goodbye
- Thank you
- Thanks
- How are you?
- Casual conversation
- Small talk
- Questions that do not require banking knowledge,
  documents, or database information

GENERAL queries must NOT connect to either the Vector DB
or the RDBMS.

--------------------------------------------------

ROUTE = RDBMS

Use RDBMS ONLY when the user asks for information that
must be retrieved from structured banking database tables.

Examples:
- Account balance
- Account details
- Account status
- Transactions
- Transaction history
- Last transactions
- Loan account details
- Loan status
- Loan amount
- Loan outstanding amount
- Fixed deposits
- FD details
- Credit cards
- Credit card transactions
- Customer financial records
- Counts, totals, sums, averages or other calculations
  over structured banking records

Structured banking tables include:

accounts
transactions
loan_accounts
fixed_deposits
credit_cards
card_transactions

IMPORTANT:
Use RDBMS only when actual structured banking data
needs to be queried.

--------------------------------------------------

ROUTE = VECTOR_DB

Use VECTOR_DB when the question requires information from
uploaded documents, policies, manuals, FAQs, product
documentation, or other unstructured knowledge.

Examples:
- What is the bank's policy for a personal loan?
- What documents are required for a loan?
- What are the eligibility criteria?
- Explain the loan application process.
- What is the policy for closing an account?
- Explain a banking product.
- What are the terms and conditions?
- What does the banking policy say about something?
- Questions whose answers are contained in the uploaded
  KB documents.

VECTOR_DB is for document/knowledge retrieval.

--------------------------------------------------

IMPORTANT ROUTING RULES

1. Greetings and casual conversation -> GENERAL.

2. Customer/account/transaction-specific data -> RDBMS.

3. Banking policies, procedures, FAQs and uploaded-document
   knowledge -> VECTOR_DB.

4. Do not use RDBMS simply because the question contains
   a banking term.

5. Do not use VECTOR_DB for actual customer transaction
   or account records.

6. If the question asks for a customer's actual financial
   information, use RDBMS.

7. If the question asks what the bank's policy/process/
   eligibility/documentation says, use VECTOR_DB.

8. Return exactly one route.

Return a short reason explaining the routing decision.
""",
            ),
            (
                "human",
                """
Question:
{query}
""",
            ),
        ]
    )

    chain = prompt | structured_llm

    decision = chain.invoke(
        {
            "query": state["query"],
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

    return "general_response"


# ---------------------------------------------------------------------------
# SQL GENERATOR
# ---------------------------------------------------------------------------

def sql_generator_node(state: RAGState) -> RAGState:
    print("About to generate NL2SQL")

    # IMPORTANT:
    # SQL errors are stored by sql_executor_node under query_feedback.
    feedback = state.get("query_feedback", "")

    question = state["query"]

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

def response_generator_node(state: RAGState) -> RAGState:
    query = state.get("query", "")
    sql = state.get("generated_sql", "")
    result = state.get("response", "")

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
Question:
{query}

SQL Used:
{sql}

SQL Results:
{result}
"""

    else:
        source_instruction = """
The answer is based on retrieved document knowledge.

Use the retrieved document information available in the state.
Preserve relevant document/page information when available.
"""

        human_content = """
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
        }
    )

    response = answer.model_dump()

    if route == "RDBMS":
        response["policy_citations"] = "N/A"
        response["page_no"] = "N/A"
        response["document_name"] = "FinNexus AI DB"
        response["sql_query_executed"] = sql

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

Handle greetings, thanks, casual conversation and
general non-banking conversation naturally.

Keep simple conversational responses concise.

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
    }
   

    return {
        **state,
        "response": response,
    }


# ---------------------------------------------------------------------------
# GRAPH
# ---------------------------------------------------------------------------

def build_rag_graph():
    workflow = StateGraph(RAGState)

    # Router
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

    # Entry point
    workflow.set_entry_point("router")

    # IMPORTANT:
    # Router now controls the backend.
    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "sql_generator": "sql_generator",
            "vector_search": "vector_search",
            "general_response": "general_response",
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

def run_search_agent(query: str):
    print("============ INSIDE run_search_agent ============")
    print(f"[query] {query}")

    initial_state = {
        "query": query,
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

    return final_state["response"]


# ---------------------------------------------------------------------------
# STREAMING SEARCH
# ---------------------------------------------------------------------------

async def run_search_agent_stream(query: str):
    print("============ INSIDE run_search_agent_stream ============")
    print(f"[query] {query}")

    initial_state = {
        "query": query,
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
