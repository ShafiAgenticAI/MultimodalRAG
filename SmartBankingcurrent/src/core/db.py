import base64
import hashlib
import json
import os
import pathlib

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from langchain_community.utilities import SQLDatabase
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()


# ============================================================================
# ENVIRONMENT / CONNECTION
# ============================================================================

_API_KEY = os.getenv("OPENAI_API_KEY")

if not _API_KEY:
    raise ValueError("OPENAI_API_KEY is not set. Check your .env file.")


_EMBED_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)


# PostgreSQL connection used for vector/document database
_PG_DSN = os.getenv(
    "PG_CONNECTION_STRING_FTS",
    "",
).replace(
    "postgresql+psycopg://",
    "postgresql://",
)

if not _PG_DSN:
    raise ValueError("PG_CONNECTION_STRING_FTS is not set. Check your .env file.")


# PostgreSQL connection used for transactional SQL database
pg_txndb_connection = os.getenv("PG_TXNDB_CONNECTION_STRING")


# ============================================================================
# EMBEDDINGS
# ============================================================================

_embeddings = OpenAIEmbeddings(
    model=_EMBED_MODEL,
    api_key=_API_KEY,
)


def get_embeddings():
    """
    Return the shared OpenAI embedding model.
    """
    return _embeddings


# ============================================================================
# SQL DATABASE
# ============================================================================


def get_sql_database() -> SQLDatabase:
    """
    Connect to the transactional/read-only database.

    Only the approved banking tables are exposed to the SQL agent.
    """

    if not pg_txndb_connection:
        raise ValueError(
            "PG_TXNDB_CONNECTION_STRING is not set. " "Check your .env file."
        )

    return SQLDatabase.from_uri(
        pg_txndb_connection,
        include_tables=[
            "accounts",
            "transactions",
            "loan_accounts",
            "fixed_deposits",
            "credit_cards",
            "card_transactions",
        ],
    )


# ============================================================================
# DATABASE CONNECTION POOL
# ============================================================================

_pool: ConnectionPool | None = None


def _get_pool() -> ConnectionPool:
    """
    Return the module-level PostgreSQL connection pool.
    """

    global _pool

    if _pool is None:
        _pool = ConnectionPool(
            _PG_DSN,
            min_size=2,
            max_size=10,
            kwargs={
                "row_factory": dict_row,
            },
        )

    return _pool


def get_db_conn():
    """
    Return a pooled PostgreSQL connection context manager.

    Usage:

        with get_db_conn() as conn:
            with conn.cursor() as cur:
                ...
    """

    return _get_pool().connection()


# ============================================================================
# LANGCHAIN PGVECTOR
# ============================================================================


def get_vector_store(
    collection_name: str = "RerankingRAGVectorStore",
):
    """
    Return the shared LangChain PGVector store.

    IMPORTANT:
    All ingestion and retrieval must use this same vector store.
    """

    return PGVector(
        collection_name=collection_name,
        connection=_PG_DSN,
        embeddings=get_embeddings(),
        use_jsonb=True,
    )


# ============================================================================
# DOCUMENT REGISTRY
# ============================================================================


def upsert_document(
    filename: str,
    source_path: str,
) -> str:
    """
    Insert a document record and return its UUID.

    Re-ingesting the same filename updates the existing document
    instead of creating a duplicate.
    """

    with get_db_conn() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                INSERT INTO documents (
                    filename,
                    source_path
                )
                VALUES (
                    %s,
                    %s
                )
                ON CONFLICT (filename) DO UPDATE
                    SET source_path = EXCLUDED.source_path,
                        ingested_at = now()
                RETURNING id
                """,
                (
                    filename,
                    source_path,
                ),
            )

            row = cur.fetchone()

        conn.commit()

    return str(row["id"])


# ============================================================================
# DELETE EXISTING PGVECTOR DOCUMENT
# ============================================================================


def _delete_pgvector_document(
    doc_id: str,
    collection_name: str = "RerankingRAGVectorStore",
) -> None:
    """
    Delete existing PGVector embeddings belonging to a document.

    This prevents duplicate vectors when the same document is
    ingested again.
    """

    with get_db_conn() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                DELETE FROM langchain_pg_embedding
                WHERE collection_id = (
                    SELECT uuid
                    FROM langchain_pg_collection
                    WHERE name = %s
                )
                AND cmetadata ->> 'doc_id' = %s
                """,
                (
                    collection_name,
                    str(doc_id),
                ),
            )

        conn.commit()


# ============================================================================
# CHUNK STORAGE
# ============================================================================


def store_chunks(
    chunks: list[dict],
    doc_id: str,
) -> int:
    """
    Store document chunks in LangChain PGVector.

    This is the vector ingestion path used by the RAG system.

    Each chunk becomes a LangChain Document:

        page_content = chunk["content"]
        metadata     = chunk["metadata"]

    The doc_id is stored in metadata so that the document's vectors
    can be deleted/replaced during re-ingestion.
    """

    if not chunks:
        return 0

    collection_name = "RerankingRAGVectorStore"

    vector_store = get_vector_store(
        collection_name=collection_name,
    )

    documents: list[Document] = []
    ids: list[str] = []

    for index, chunk in enumerate(chunks):

        content = chunk.get("content", "")

        if not content:
            continue

        # Copy metadata so we don't modify the original chunk.
        metadata = dict(chunk.get("metadata") or {})

                # ------------------------------------------------------------
                # Required identifiers
        source_file = metadata.get("source_file", "").lower()
        content = chunk.get("content", "").lower()
        section = metadata.get("section", "").lower()


        text_for_classification = (
            source_file
            + " "
            + content[:500]
            + " "
            + section
        )


        if (
            "fixed deposit" in text_for_classification
            or "fd" in text_for_classification
            or "deposit interest" in text_for_classification
        ):
            metadata["product_type"] = "fixed_deposit"


        elif (
            "credit card" in text_for_classification
            or "cash advance" in text_for_classification
            or "revolving credit" in text_for_classification
        ):
            metadata["product_type"] = "credit_card"


        elif (
            "home loan" in text_for_classification
            or "foreclosure" in text_for_classification
            or "prepayment" in text_for_classification
        ):
            metadata["product_type"] = "home_loan"


        else:
            metadata["product_type"] = "unknown"
    

        # ------------------------------------------------------------
        # Handle image data
        # ------------------------------------------------------------

        image_base64 = metadata.pop(
            "image_base64",
            None,
        )

        image_path = None

        if image_base64:

            image_bytes = base64.b64decode(image_base64)

            img_dir = pathlib.Path("data/images")

            img_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            img_hash = hashlib.sha256(image_bytes).hexdigest()[:16]

            img_file = img_dir / f"{doc_id}_{img_hash}.png"

            img_file.write_bytes(image_bytes)

            image_path = str(img_file)

            metadata["image_path"] = image_path
            metadata["mime_type"] = "image/png"

        # ------------------------------------------------------------
        # Make position JSON-safe
        # ------------------------------------------------------------

        if metadata.get("position") is not None:

            try:
                json.dumps(metadata["position"])

            except TypeError:

                metadata["position"] = str(metadata["position"])

        # ------------------------------------------------------------
        # Create LangChain Document
        # ------------------------------------------------------------

        document = Document(
            page_content=content,
            metadata=metadata,
        )

        documents.append(document)

        # Deterministic chunk ID.
        #
        # This is useful when re-ingesting a document.
        chunk_id = f"{doc_id}_{index}"

        ids.append(chunk_id)

    if not documents:
        return 0

    # ------------------------------------------------------------
    # Delete old vectors for this document
    # ------------------------------------------------------------

    _delete_pgvector_document(
        doc_id=doc_id,
        collection_name=collection_name,
    )

    # ------------------------------------------------------------
    # Add documents to PGVector
    #
    # PGVector automatically creates embeddings using
    # get_embeddings().
    # ------------------------------------------------------------

    vector_store.add_documents(
        documents=documents,
        ids=ids,
    )

    return len(documents)


# ============================================================================
# VECTOR SEARCH
# ============================================================================


def similarity_search(
    query: str,
    k: int = 5,
    chunk_type: str | None = None,
):
    """
    Perform vector similarity search using PGVector.

    This function is retained because other parts of the application
    may already import similarity_search().
    """

    vector_store = get_vector_store()

    if chunk_type:

        docs = vector_store.similarity_search(
            query,
            k=k,
            filter={
                "chunk_type": chunk_type,
            },
        )

    else:

        docs = vector_store.similarity_search(
            query,
            k=k,
        )

    return docs


# ============================================================================
# CHUNK LISTING / DEBUGGING
# ============================================================================


def get_all_chunks(
    chunk_type: str | None = None,
    limit: int = 200,
) -> list[dict]:
    """
    Return chunks from the existing multimodal_chunks table.

    This function is retained for preview/debugging.

    Vector retrieval itself is performed through PGVector.
    """

    type_clause = "WHERE chunk_type = %(chunk_type)s" if chunk_type else ""

    sql = f"""
        SELECT
            id,
            content,
            chunk_type,
            page_number,
            section,
            source_file,
            element_type,
            image_path,
            mime_type,
            position,
            metadata
        FROM multimodal_chunks
        {type_clause}
        ORDER BY
            page_number ASC NULLS LAST,
            id ASC
        LIMIT %(limit)s
    """

    with get_db_conn() as conn:

        with conn.cursor() as cur:

            cur.execute(
                sql,
                {
                    "chunk_type": chunk_type,
                    "limit": limit,
                },
            )

            rows = cur.fetchall()

    results = []

    for row in rows:

        row = dict(row)

        img_path = row.pop(
            "image_path",
            None,
        )

        if img_path and os.path.exists(img_path):

            row["image_base64"] = base64.b64encode(
                pathlib.Path(img_path).read_bytes()
            ).decode()

        else:

            row["image_base64"] = None

        results.append(row)

    return results
