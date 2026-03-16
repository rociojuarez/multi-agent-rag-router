"""
Módulo RAG para ingesta, procesamiento y recuperación de documentos.

Proporciona funciones para cargar documentos, dividirlos en chunks,
crear embeddings y gestionar vector stores con ChromaDB.
"""

from src.rag.document_loader import (
    load_documents,
    split_documents,
    load_and_split_all,
)
from src.rag.vector_store import (
    create_vector_store,
    create_all_vector_stores,
    get_retriever,
    load_existing_vector_stores,
)

__all__ = [
    "load_documents",
    "split_documents",
    "load_and_split_all",
    "create_vector_store",
    "create_all_vector_stores",
    "get_retriever",
    "load_existing_vector_stores",
]
