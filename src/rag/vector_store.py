"""
Módulo de gestión de vector stores con ChromaDB.

Responsabilidades:
- Crear y gestionar colecciones en ChromaDB
- Embedear documentos con OpenAI embeddings
- Persistir colecciones en disco
- Crear retrievers para consultas semánticas
- Cargar colecciones pre-existentes sin re-embedear

ChromaDB proporciona almacenamiento vectorial eficiente y persistencia local.
"""

import logging
import os
from typing import Dict, List

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config import (
    HR_COLLECTION,
    TECH_COLLECTION,
    FINANCE_COLLECTION,
    LEGAL_COLLECTION,
    DEPARTMENT_CONFIG,
    EMBEDDING_MODEL,
)

# Configurar logging
logger = logging.getLogger(__name__)

# Mapeo de departamentos a nombres de colecciones
DEPT_TO_COLLECTION = {
    "hr": HR_COLLECTION,
    "tech": TECH_COLLECTION,
    "finance": FINANCE_COLLECTION,
    "legal": LEGAL_COLLECTION,
}


def create_vector_store(
    department: str,
    chunks: List[Document],
    collection_name: str,
    persist_directory: str = "./chroma_db",
    embedding_model: str = EMBEDDING_MODEL,
) -> Chroma:
    """
    Crea o carga una colección en ChromaDB con embeddings de OpenAI.

    Si la colección ya existe con documentos, la retorna sin duplicar.
    De lo contrario, crea una nueva colección e embebea los chunks.

    Args:
        department: Nombre del departamento (hr, tech, finance, legal)
        chunks: Lista de Documents (chunks) a embedear
        collection_name: Nombre de la colección en ChromaDB
        persist_directory: Ruta donde persiste ChromaDB (default: "./chroma_db")
        embedding_model: Modelo de OpenAI para embeddings (default: EMBEDDING_MODEL de config)

    Returns:
        Objeto Chroma con la colección cargada

    Raises:
        ValueError: Si no hay chunks para procesar
    """
    if not chunks:
        logger.warning(f"No hay chunks para procesar en departamento {department}")
        raise ValueError(f"No hay chunks para procesar en departamento {department}")

    logger.info(f"Iniciando creación de vector store para {department} (colección: {collection_name})")

    # Crear embeddings
    embeddings = OpenAIEmbeddings(model=embedding_model)

    # Crear directorio de persistencia si no existe
    os.makedirs(persist_directory, exist_ok=True)

    # Verificar si la colección ya existe con documentos
    try:
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory,
        )

        # Verificar si la colección tiene documentos
        collection_size = vector_store._collection.count()
        if collection_size > 0:
            logger.info(
                f"Colección {collection_name} ya existe con {collection_size} documentos. "
                "Usando colección existente sin duplicar."
            )
            return vector_store

    except Exception as e:
        logger.debug(f"Colección no existe o error al cargar: {e}")

    # Crear nueva colección con chunks
    logger.info(f"Creando nueva colección {collection_name} con {len(chunks)} chunks...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )

    logger.info(f"Vector store para {department} creado exitosamente")
    return vector_store


def create_all_vector_stores(
    chunks_by_department: Dict[str, List[Document]],
    persist_directory: str = "./chroma_db",
) -> Dict[str, Chroma]:
    """
    Crea vector stores para todos los departamentos.

    Itera sobre el diccionario de chunks por departamento y crea
    una colección en ChromaDB para cada uno usando los nombres
    de colección definidos en config.py.

    Args:
        chunks_by_department: Dict con estructura {"hr": [Document, ...], ...}
        persist_directory: Ruta donde persisten los vector stores (default: "./chroma_db")

    Returns:
        Dict con estructura {"hr": Chroma, "tech": Chroma, ...}
    """
    logger.info("Iniciando creación de vector stores para todos los departamentos")

    vector_stores = {}

    for dept, chunks in chunks_by_department.items():
        if not chunks:
            logger.warning(f"No hay chunks para departamento {dept}, saltando...")
            continue

        collection_name = DEPT_TO_COLLECTION.get(dept)
        if not collection_name:
            logger.error(f"No se encontró nombre de colección para departamento {dept}")
            continue

        try:
            vector_store = create_vector_store(
                department=dept,
                chunks=chunks,
                collection_name=collection_name,
                persist_directory=persist_directory,
            )
            vector_stores[dept] = vector_store
            logger.info(f"Vector store para {dept} completado")

        except Exception as e:
            logger.error(f"Error al crear vector store para {dept}: {e}")

    logger.info(f"Creación de vector stores completada. Total: {len(vector_stores)} departamentos")
    return vector_stores


def get_retriever(
    vector_store: Chroma,
    k: int = 4,
    search_type: str = "similarity",
    lambda_mult: float = 0.7,
) -> BaseRetriever:
    """
    Crea un retriever a partir de un vector store existente.

    El retriever se usa para buscar documentos relevantes dados una consulta.
    Soporta búsqueda por similitud o búsqueda con diversidad (MMR).

    Args:
        vector_store: Objeto Chroma con documentos embedeados
        k: Número de documentos a recuperar (default: 4)
        search_type: Tipo de búsqueda: "similarity" o "mmr" (default: "similarity")
        lambda_mult: Parámetro de diversidad MMR; 0 = máxima diversidad, 1 = pura similitud (default: 0.7)

    Returns:
        BaseRetriever configurado para consultas semánticas

    Raises:
        ValueError: Si search_type no es válido
    """
    if search_type not in ["similarity", "mmr"]:
        raise ValueError(f"search_type debe ser 'similarity' o 'mmr', recibido: {search_type}")

    logger.info(f"Creando retriever: k={k}, search_type={search_type}, lambda_mult={lambda_mult}")

    if search_type == "mmr":
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "lambda_mult": lambda_mult, "fetch_k": k * 3},
        )
    else:
        retriever = vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k},
        )

    return retriever


def load_existing_vector_stores(
    persist_directory: str = "./chroma_db",
) -> Dict[str, Chroma]:
    """
    Carga vector stores ya persistidos sin re-embedear.

    Útil cuando ya se ejecutó la ingesta y solo se necesitan
    cargar las colecciones existentes para consultas.

    Args:
        persist_directory: Ruta donde están persistidas las colecciones (default: "./chroma_db")

    Returns:
        Dict con estructura {"hr": Chroma, "tech": Chroma, ...}
        Solo incluye colecciones que existan en disco
    """
    if not os.path.exists(persist_directory):
        logger.warning(f"Directorio de persistencia no existe: {persist_directory}")
        return {}

    logger.info(f"Cargando vector stores existentes desde {persist_directory}")

    vector_stores = {}
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    for dept, collection_name in DEPT_TO_COLLECTION.items():
        try:
            vector_store = Chroma(
                collection_name=collection_name,
                embedding_function=embeddings,
                persist_directory=persist_directory,
            )

            collection_size = vector_store._collection.count()
            if collection_size > 0:
                vector_stores[dept] = vector_store
                logger.info(f"Colección {collection_name} cargada ({collection_size} documentos)")
            else:
                logger.debug(f"Colección {collection_name} existe pero está vacía")

        except Exception as e:
            logger.debug(f"No se pudo cargar colección {collection_name}: {e}")

    logger.info(f"Vector stores cargados: {len(vector_stores)} departamentos")
    return vector_stores
