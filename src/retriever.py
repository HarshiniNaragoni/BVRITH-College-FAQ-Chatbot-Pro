"""Retriever wrapper for the BVRITH College FAQ Chatbot.

Provides a configurable retriever over ChromaDB with top-k and metadata filtering.
"""

import sys
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import config
from src.logger import logger


def get_embeddings() -> OpenAIEmbeddings:
    """Get the embedding model."""
    return OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
    )


def get_vector_store() -> Chroma:
    """Load the persisted ChromaDB vector store."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=config.CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=config.COLLECTION_NAME,
    )


def retrieve(
    query: str,
    top_k: int = 5,
    section_filter: Optional[str] = None,
) -> List[Document]:
    """Retrieve relevant chunks for a query with optional metadata filter."""
    vector_store = get_vector_store()
    filter_dict = {}
    if section_filter:
        filter_dict["section"] = section_filter
    retriever = vector_store.as_retriever(
        search_kwargs={"k": max(3, min(top_k, 10)), "filter": filter_dict if filter_dict else None}
    )
    docs = retriever.invoke(query)
    logger.info(f"Retrieved {len(docs)} chunks for query: {query[:60]}...")
    return docs


def retrieve_with_scores(query: str, top_k: int = 5, section_filter: Optional[str] = None):
    """Retrieve chunks with similarity scores for debugging."""
    vector_store = get_vector_store()
    filter_dict = {}
    if section_filter:
        filter_dict["section"] = section_filter
    return vector_store.similarity_search_with_relevance_scores(
        query, k=max(3, min(top_k, 10)), filter=filter_dict if filter_dict else None
    )


def get_chunk_count() -> int:
    """Get the total number of chunks in the vector store."""
    try:
        return get_vector_store()._collection.count()
    except Exception:
        return 0


def main():
    """CLI test mode for retriever."""
    import argparse
    parser = argparse.ArgumentParser(description="Test ChromaDB retriever")
    parser.add_argument("--query", type=str, required=True, help="Query string")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks")
    parser.add_argument("--section", type=str, default=None, help="Section filter")
    args = parser.parse_args()

    results = retrieve_with_scores(args.query, args.top_k, args.section)
    print(f"\n{'='*60}")
    print(f"Query: {args.query}")
    print(f"{'='*60}")
    print(f"\nRetrieved {len(results)} chunks:\n")
    for i, (doc, score) in enumerate(results, 1):
        print(f"[{i}] Score: {score:.4f}")
        print(f"    Source: {doc.metadata.get('source', 'unknown')}")
        print(f"    Content preview: {doc.page_content[:200]}...\n")


if __name__ == "__main__":
    main()