from fastapi import APIRouter, HTTPException, status, UploadFile, File
from src.api.v1.services.upload_service import call_file_ingestion

router = APIRouter(prefix="/api/v1/upload", tags=["upload"])


@router.post("/", status_code=status.HTTP_201_CREATED)
async def upload_file(file: UploadFile = File(...)):

    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No file was uploaded.")

    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:

        result = await call_file_ingestion(file=file)

        return {
            "filename": file.filename,
            "status": "File upload and ingestion completed successfully.",
            "details": result,
        }

    except Exception as e:
        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
