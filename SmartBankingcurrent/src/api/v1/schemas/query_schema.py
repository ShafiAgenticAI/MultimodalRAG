from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: str = Field(description="user or assistant")
    content: str


class QueryRequest(BaseModel):
    query: str = Field(description="The user's question")
    session_id: str | None = Field(default=None, description="Client session identifier")
    chat_history: list[ChatTurn] = Field(default_factory=list, description="Recent conversation history")


class Citation(BaseModel):
    source: str = "Unknown document"
    page: str = "N/A"
    section: str = "N/A"
    chunk_type: str = "N/A"
    score: float | None = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    policy_citations: str
    page_no: str
    document_name: str
    citations: list[Citation] = Field(default_factory=list)
    route: str | None = None
    session_id: str | None = None
    sql_query_executed: str | None = None


class AIResponse(BaseModel):
    query: str = Field(description="The given query by user")
    answer: str = Field(description="The generated response")
    policy_citations: str = Field(default="N/A", description="Policy citation summary")
    page_no: str = Field(default="N/A", description="Page number in the metadata")
    document_name: str = Field(default="N/A", description="Name of the document")
    citations: list[Citation] = Field(default_factory=list)
