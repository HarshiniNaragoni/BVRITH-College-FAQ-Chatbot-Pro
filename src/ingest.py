"""Document ingestion pipeline for the BVRITH College FAQ Chatbot.

Loads the BVRITH_Knowledge_Base.docx document, splits it into chunks using
RecursiveCharacterTextSplitter (chunk_size=800, chunk_overlap=120), generates
embeddings via OpenRouter, and persists to local ChromaDB.

Usage:
    python -m src.ingest
"""

import hashlib
import os
import sys
import time
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import config
from src.logger import logger


def get_document_hash(filepath: str) -> str:
    """Compute SHA-256 hash of the document file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_document(filepath: str) -> list:
    """Load the .docx document using Docx2txtLoader."""
    logger.info(f"Loading document: {filepath}")
    loader = Docx2txtLoader(filepath)
    documents = loader.load()
    logger.info(f"Loaded {len(documents)} document(s)")
    return documents


def split_documents(documents: list) -> list:
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Split into {len(chunks)} chunks")
    return chunks


def get_embeddings() -> OpenAIEmbeddings:
    """Get the embedding model via OpenRouter."""
    if not config.OPENROUTER_API_KEY:
        logger.error("OPENROUTER_API_KEY not set in .env")
        sys.exit(1)
    return OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
    )


def create_vector_store(chunks: list, embeddings) -> Chroma:
    """Create and persist ChromaDB vector store with batch embedding and retries."""
    persist_dir = config.CHROMA_PERSIST_DIR
    logger.info(f"Persisting to ChromaDB at: {persist_dir}")

    os.makedirs(persist_dir, exist_ok=True)
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name=config.COLLECTION_NAME,
    )

    from openai import OpenAI
    raw_client = OpenAI(
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
    )

    batch_size = 5
    max_retries = 5
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [c.page_content for c in batch]
        metadatas = [c.metadata for c in batch]
        ids = [f"chunk_{start + i}" for i in range(len(batch))]

        for attempt in range(max_retries):
            try:
                resp = raw_client.embeddings.create(
                    model=config.EMBEDDING_MODEL,
                    input=texts,
                )
                embeds = [d.embedding for d in resp.data]
                vector_store._collection.add(
                    ids=ids,
                    embeddings=embeds,
                    documents=texts,
                    metadatas=metadatas,
                )
                logger.info(f"  Embedded batch {start // batch_size + 1} ({len(batch)} chunks)")
                time.sleep(1)
                break
            except Exception as e:
                logger.warning(f"  Batch {start // batch_size + 1} attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    wait = 3 * (attempt + 1)
                    logger.info(f"  Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise

    count = vector_store._collection.count()
    logger.info(f"Stored {count} vectors")
    return vector_store


def verify_persistence() -> bool:
    """Verify ChromaDB was persisted by reloading and checking count."""
    persist_dir = config.CHROMA_PERSIST_DIR
    if not os.path.exists(persist_dir):
        logger.error(f"ChromaDB directory not found: {persist_dir}")
        return False

    embeddings = get_embeddings()
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name=config.COLLECTION_NAME,
    )
    count = vector_store._collection.count()
    logger.info(f"Verified persistence: {count} vectors in store")
    return count > 0


def main():
    """Run the ingestion pipeline."""
    logger.info("=" * 60)
    logger.info("BVRITH Knowledge Base Ingestion Started")
    logger.info("=" * 60)

    doc_path = config.KNOWLEDGE_BASE_PATH
    if not os.path.exists(doc_path):
        logger.error(f"Knowledge base not found: {doc_path}")
        sys.exit(1)

    persist_dir = config.CHROMA_PERSIST_DIR

    # Check if already indexed with same document hash
    doc_hash = get_document_hash(doc_path)
    hash_file = os.path.join(persist_dir, ".document_hash")

    if os.path.exists(persist_dir) and os.path.exists(hash_file):
        with open(hash_file, "r") as f:
            stored_hash = f.read().strip()
        if stored_hash == doc_hash:
            logger.info("Document unchanged. Skipping re-indexing.")
            verify_persistence()
            return

    # Full pipeline
    documents = load_document(doc_path)
    chunks = split_documents(documents)
    embeddings = get_embeddings()
    create_vector_store(chunks, embeddings)
    verify_persistence()

    # Store document hash for change detection
    os.makedirs(persist_dir, exist_ok=True)
    with open(hash_file, "w") as f:
        f.write(doc_hash)

    logger.info("Ingestion complete.")


if __name__ == "__main__":
    main()
