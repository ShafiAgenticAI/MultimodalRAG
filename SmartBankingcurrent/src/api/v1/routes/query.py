from fastapi import APIRouter

from src.api.v1.schemas.query_schema import QueryRequest, QueryResponse
from src.api.v1.services.query_service import query_documents

router = APIRouter(prefix="/api/v1/query", tags=["query"])


@router.post("/", response_model=QueryResponse)
def query_endpoint(request: QueryRequest) -> QueryResponse:
    result = query_documents(
        query=request.query,
        session_id=request.session_id,
        chat_history=[turn.model_dump() for turn in request.chat_history[-10:]],
    )
    return result
