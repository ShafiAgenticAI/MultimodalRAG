import shutil
from pathlib import Path

from src.ingestion.ingestion import run_ingestion

DATA_FOLDER = Path("data")


async def call_file_ingestion(file):

    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    file_path = DATA_FOLDER / file.filename

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    print(f"File uploaded: {file_path}")
    print("Starting ingestion...")

    result = run_ingestion(str(file_path))

    return result
